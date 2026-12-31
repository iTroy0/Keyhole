//! Minimal zero-crate Linux io_uring backend for ssdprobe (raw syscalls via `libc`).
//! Uses IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN, IORING_REGISTER_FILES,
//! and batched SQE submission in a single `io_uring_enter` syscall per completion cycle.

use std::io;
use std::os::unix::io::RawFd;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

const IORING_OFF_SQ_RING: i64 = 0x0;
const IORING_OFF_CQ_RING: i64 = 0x800_0000;
const IORING_OFF_SQES: i64 = 0x1000_0000;

const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;

const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_REGISTER_FILES: u32 = 2;

const IORING_OP_READ: u8 = 22;
const IOSQE_FIXED_FILE: u8 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CqRingOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: SqRingOffsets,
    cq_off: CqRingOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad2: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Cqe {
    pub(super) user_data: u64,
    pub(super) res: i32,
    pub(super) flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<Params>() == 120);
    assert!(std::mem::size_of::<Sqe>() == 64);
    assert!(std::mem::size_of::<Cqe>() == 16);
};

pub(super) struct Ring {
    fd: RawFd,
    sq_ptr: *mut u8,
    sq_len: usize,
    cq_ptr: *mut u8,
    cq_len: usize,
    sqes_ptr: *mut Sqe,
    sqes_len: usize,
    sq_head: *const AtomicU32,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_array: *mut u32,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const Cqe,
    local_sq_tail: u32,
    pending: u32,
    pub(super) fixed_files: bool,
    pub(super) setup_flags: u32,
}

impl Ring {
    pub(super) fn new(entries: u32, files: &[RawFd]) -> io::Result<Ring> {
        let entries = entries.next_power_of_two().max(4);
        let want = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
        let (fd, params, setup_flags) = match setup_raw(entries, want) {
            Ok((fd, p)) => (fd, p, want),
            Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
                let (fd, p) = setup_raw(entries, 0)?;
                (fd, p, 0)
            }
            Err(e) => return Err(e),
        };

        let sq_len = params.sq_off.array as usize + params.sq_entries as usize * std::mem::size_of::<u32>();
        let cq_len = params.cq_off.cqes as usize + params.cq_entries as usize * std::mem::size_of::<Cqe>();
        let single_mmap = params.features & IORING_FEAT_SINGLE_MMAP != 0;
        let map_sq_len = if single_mmap { sq_len.max(cq_len) } else { sq_len };
        let sqes_len = params.sq_entries as usize * std::mem::size_of::<Sqe>();

        let map = |len: usize, off: i64| unsafe {
            let p = libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd,
                off,
            );
            if p == libc::MAP_FAILED { Err(io::Error::last_os_error()) } else { Ok(p as *mut u8) }
        };

        let sq_ptr = match map(map_sq_len, IORING_OFF_SQ_RING) {
            Ok(p) => p,
            Err(e) => {
                unsafe { libc::close(fd) };
                return Err(e);
            }
        };
        let cq_ptr = if single_mmap {
            sq_ptr
        } else {
            match map(cq_len, IORING_OFF_CQ_RING) {
                Ok(p) => p,
                Err(e) => {
                    unsafe {
                        libc::munmap(sq_ptr as *mut libc::c_void, map_sq_len);
                        libc::close(fd);
                    }
                    return Err(e);
                }
            }
        };
        let sqes_ptr = match map(sqes_len, IORING_OFF_SQES) {
            Ok(p) => p as *mut Sqe,
            Err(e) => {
                unsafe {
                    if !single_mmap {
                        libc::munmap(cq_ptr as *mut libc::c_void, cq_len);
                    }
                    libc::munmap(sq_ptr as *mut libc::c_void, map_sq_len);
                    libc::close(fd);
                }
                return Err(e);
            }
        };

        let mut fixed_files = false;
        if !files.is_empty() {
            let r = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_register,
                    fd,
                    IORING_REGISTER_FILES as libc::c_uint,
                    files.as_ptr(),
                    files.len() as libc::c_uint,
                )
            };
            if r == 0 {
                fixed_files = true;
            }
        }

        let (sq_head, sq_tail, sq_mask, sq_array, cq_head, cq_tail, cq_mask, cqes) = unsafe {
            (
                sq_ptr.add(params.sq_off.head as usize) as *const AtomicU32,
                sq_ptr.add(params.sq_off.tail as usize) as *const AtomicU32,
                *(sq_ptr.add(params.sq_off.ring_mask as usize) as *const u32),
                sq_ptr.add(params.sq_off.array as usize) as *mut u32,
                cq_ptr.add(params.cq_off.head as usize) as *const AtomicU32,
                cq_ptr.add(params.cq_off.tail as usize) as *const AtomicU32,
                *(cq_ptr.add(params.cq_off.ring_mask as usize) as *const u32),
                cq_ptr.add(params.cq_off.cqes as usize) as *const Cqe,
            )
        };
        let local_sq_tail = unsafe { (*sq_tail).load(Ordering::Relaxed) };
        Ok(Ring {
            fd,
            sq_ptr,
            sq_len: map_sq_len,
            cq_ptr,
            cq_len: if single_mmap { 0 } else { cq_len },
            sqes_ptr,
            sqes_len,
            sq_head,
            sq_tail,
            sq_mask,
            sq_array,
            cq_head,
            cq_tail,
            cq_mask,
            cqes,
            local_sq_tail,
            pending: 0,
            fixed_files,
            setup_flags,
        })
    }

    /// Stages one OP_READ SQE without calling `io_uring_enter`.
    pub(super) fn push_read(&mut self, fd_or_idx: RawFd, offset: u64, buf: *mut u8, len: u32, user_data: u64) -> bool {
        let head = unsafe { (*self.sq_head).load(Ordering::Acquire) };
        if self.local_sq_tail.wrapping_sub(head) > self.sq_mask {
            return false;
        }
        let idx = (self.local_sq_tail & self.sq_mask) as usize;
        let sqe = Sqe {
            opcode: IORING_OP_READ,
            flags: if self.fixed_files { IOSQE_FIXED_FILE } else { 0 },
            fd: fd_or_idx,
            off: offset,
            addr: buf as u64,
            len,
            user_data,
            ..Default::default()
        };
        unsafe {
            self.sqes_ptr.add(idx).write(sqe);
            self.sq_array.add(idx).write(idx as u32);
        }
        self.local_sq_tail = self.local_sq_tail.wrapping_add(1);
        self.pending += 1;
        true
    }

    /// Publishes all staged SQEs and waits for at least `min_complete` CQEs in one syscall.
    pub(super) fn submit_and_wait(&mut self, min_complete: u32) -> io::Result<()> {
        let to_submit = self.pending;
        if to_submit > 0 {
            unsafe { (*self.sq_tail).store(self.local_sq_tail, Ordering::Release) };
            self.pending = 0;
        }
        let flags = if min_complete > 0 { IORING_ENTER_GETEVENTS } else { 0 };
        loop {
            let r = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd,
                    to_submit,
                    min_complete,
                    flags,
                    ptr::null::<libc::c_void>(),
                    0usize,
                )
            };
            if r >= 0 {
                return Ok(());
            }
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::EINTR) {
                return Err(e);
            }
        }
    }

    /// Drains all currently ready CQEs into `out` and advances the CQ head once.
    pub(super) fn pop_cqes(&mut self, out: &mut Vec<Cqe>) {
        let mut head = unsafe { (*self.cq_head).load(Ordering::Relaxed) };
        let tail = unsafe { (*self.cq_tail).load(Ordering::Acquire) };
        while head != tail {
            let cqe = unsafe { self.cqes.add((head & self.cq_mask) as usize).read() };
            out.push(cqe);
            head = head.wrapping_add(1);
        }
        if head != unsafe { (*self.cq_head).load(Ordering::Relaxed) } {
            unsafe { (*self.cq_head).store(head, Ordering::Release) };
        }
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.sqes_ptr as *mut libc::c_void, self.sqes_len);
            if self.cq_len > 0 {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_len);
            }
            libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_len);
            libc::close(self.fd);
        }
    }
}

fn setup_raw(entries: u32, flags: u32) -> io::Result<(RawFd, Params)> {
    let mut params = Params { flags, ..Default::default() };
    let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, &mut params as *mut Params) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((fd as RawFd, params))
}
