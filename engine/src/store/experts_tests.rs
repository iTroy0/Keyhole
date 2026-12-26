//! `Store::open_as` on experts that are not Qwen4's: made-up files of two parts, two matrices an expert, packings that
//! differ by layer, a layer whose matrices lie in both files; and the files of the architecture that has such experts.

use super::{Experts, Packing, Place, Rooms, Store, PAGE};
use crate::kquant_kernels::{pack_expert, pack_two, Layout};
use crate::kquants::Kq;
use crate::nemo::{ledger, shape::{self, Shape}, tiny};
use crate::sources::testfile::dir;
use std::cell::Cell;
use std::io::{ErrorKind, Read as _, Seek as _, SeekFrom};
use std::rc::Rc;

const EXPERTS: usize = 6;
const COLS: usize = 256;
const FF: usize = 512;
/// By layer the packing of gate and up, and of down.
const KINDS: [[Kq; 2]; 3] = [[Kq::Mxfp4, Kq::Mxfp4], [Kq::Iq4xs, Kq::Q5k], [Kq::Q2k, Kq::Mxfp4]];
/// The tensors in the order in which they are written, (layer, part): layer 1's up and down are in different files.
const FILES: [&[(usize, usize)]; 2] = [&[(0, 2), (0, 0), (1, 1), (0, 1), (1, 0)], &[(1, 2), (2, 1), (2, 0), (2, 2)]];
const ALL: u32 = (KINDS.len() * EXPERTS) as u32;

fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state >> 16
}

/// `n` random bytes that are weights in `kq`: an MXFP4 block's exponent byte is 2 to 254.
fn weights(kq: Kq, n: usize, state: &mut u64) -> Vec<u8> {
    let mut bytes: Vec<u8> = (0..n).map(|_| random(state) as u8).collect();
    if kq == Kq::Mxfp4 {
        bytes.iter_mut().step_by(17).for_each(|e| *e = 2 + *e % 253);
    }
    bytes
}

fn kind(l: usize, part: usize) -> Kq {
    KINDS[l][part / 2]
}

/// Bytes of one matrix.
fn size(l: usize, part: usize) -> usize {
    COLS * FF / 256 * kind(l, part).block_bytes()
}

/// A made-up model's experts as they were written.
struct Made {
    tensors: Vec<[Vec<u8>; 3]>,
    first: usize, // the first part an expert has
}

impl Made {
    /// Writes the model, `cut` bytes short at the second file's end, and says where everything is.
    fn write(name: &str, gate: bool, cut: usize) -> (Made, Experts) {
        let mut state = 0x9E37_79B9_7F4A_7C15;
        let first = if gate { 0 } else { 1 };
        let tensors: Vec<[Vec<u8>; 3]> = (0..KINDS.len()).map(|l| [0, 1, 2].map(|p| if p < first { vec![] } else { weights(kind(l, p), EXPERTS * size(l, p), &mut state) })).collect();
        let (folder, mut places) = (dir(name), vec![[None; 3]; KINDS.len()]);
        let files = [0, 1].map(|f| {
            let mut bytes = vec![0xee; 5 * PAGE / 4];
            for &(l, p) in FILES[f].iter().filter(|t| t.1 >= first) {
                bytes.resize(bytes.len().next_multiple_of(32) + 32 * (l + p), 0xee);
                places[l][p] = Some(Place { packing: Packing::Kq(kind(l, p)), file: f, offset: bytes.len() as u64 });
                bytes.extend(&tensors[l][p]);
            }
            bytes.truncate(bytes.len() - f * cut);
            let path = folder.join(format!("part-{f}"));
            std::fs::write(&path, bytes).unwrap();
            path
        });
        (Made { tensors, first }, Experts { experts: EXPERTS, per_token: 2, cols: COLS, ff: FF, act: None, rooms: Rooms::Largest, files: files.to_vec(), places })
    }

    fn matrix(&self, id: u32, part: usize) -> &[u8] {
        let (l, e) = (id as usize / EXPERTS, id as usize % EXPERTS);
        if part < self.first { &[] } else { &self.tensors[l][part][e * size(l, part)..][..size(l, part)] }
    }

    /// The expert as VRAM holds it.
    fn packed(&self, id: u32) -> Vec<u8> {
        let l = id as usize / EXPERTS;
        let [gate, up, down] = [0, 1, 2].map(|p| (self.matrix(id, p), kind(l, p)));
        if self.first == 0 {
            let mut dst = vec![0; Layout::new(COLS, FF, [gate.1, up.1, down.1]).bytes()];
            pack_expert([gate, up, down], COLS, FF, &mut dst);
            return dst;
        }
        let mut dst = vec![0; Layout::two(COLS, FF, [up.1, down.1]).bytes()];
        pack_two([up, down], COLS, FF, &mut dst).unwrap();
        dst
    }

    fn check(&self, store: &Store, id: u32) {
        for part in 0..3 {
            assert!(store.matrix(id, part) == self.matrix(id, part), "expert {id}, part {part}");
        }
    }
}

/// Pages of a slot: the largest up, in MXFP4 or IQ4_XS, and the largest down, in Q5_K, each with a page to begin in.
const UP: usize = 17 + 1;
const DOWN: usize = 22 + 1;

fn open(what: Experts, slots: usize) -> Store {
    let pages = UP + DOWN + if what.places[0][0].is_some() { UP } else { 0 };
    let store = Store::open_as(what, slots * pages * PAGE, None).unwrap();
    assert_eq!((store.slots, store.slot_bytes()), (slots, pages * PAGE));
    store
}

fn held(store: &Store) -> Vec<u32> {
    (0..ALL).filter(|&id| store.holds(id)).collect()
}

fn read(store: &Store) -> u64 {
    store.readers.drive.lock().unwrap().bytes
}

fn bytes_of(id: u32) -> u64 {
    let l = id as usize / EXPERTS;
    (size(l, 1) + size(l, 2)) as u64
}

#[test]
fn two_matrices_from_two_files() {
    let (made, what) = Made::write("experts-two", false, 0);
    let mut store = open(what, 5);
    assert_eq!((store.layers, store.experts, store.per_token, store.act), (3, EXPERTS, 2, None));
    assert_eq!((0..3).map(|p| store.layer_bytes(2, p)).collect::<Vec<_>>(), [0, 512 * 84, 512 * 136]);
    assert_eq!(store.expert_bytes(), 512 * (136 + 176), "the largest layer's");
    // Every expert, three at a time, through five slots.
    for ids in (0..ALL).collect::<Vec<_>>().chunks(3) {
        assert_eq!(store.get(ids).unwrap(), 3);
        ids.iter().for_each(|&id| made.check(&store, id));
    }
    assert_eq!(read(&store), (0..ALL).map(bytes_of).sum::<u64>());
    // The last call's three stay, and of the call before two: 14 was in the first slot of the three.
    assert_eq!(held(&store), [12, 13, 15, 16, 17]);
    assert_eq!(store.get(&[13, 17]).unwrap(), 0);
    // Asked for and waited for; 12 is unused the longest.
    assert_eq!(store.ask(&[17, 0]).unwrap(), 1);
    assert!(store.holds(0) && !store.holds(12));
    store.wait(&[17, 0]).unwrap();
    assert!(store.arrived(0) && store.arrived(17));
    made.check(&store, 0);
    made.check(&store, 17);
    // Read ahead, then asked for: no read of its own.
    store.prefetch(&[7, 0]).unwrap();
    assert_eq!((store.get(&[7]).unwrap(), store.read_ahead), (0, [1, 1]));
    made.check(&store, 7);
    assert!(!store.holds(15));
}

/// What has a slot, and every number a call returns, follows from the calls alone: the same for experts of two matrices as
/// for experts of three, whichever call it is.
#[test]
fn the_same_experts_are_held_as_with_a_gate() {
    let models = [false, true].map(|gate| Made::write(&format!("experts-gate-{gate}"), gate, 0));
    let [(two, a), (three, b)] = models;
    let mut both = [(two, open(a, 7)), (three, open(b, 7))];
    let packed: [Vec<Vec<u8>>; 2] = [0, 1].map(|m| (0..ALL).map(|id| both[m].0.packed(id)).collect());
    both.iter_mut().for_each(|(_, store)| store.copies_from(Box::new(|| true)));
    let (mut state, mut pinned) = (77, vec![]);
    for step in 0..600 {
        if step == 200 {
            both.iter_mut().for_each(|(_, store)| store.keep_by_worth(40));
        }
        let mut ids: Vec<u32> = (0..2).map(|_| (random(&mut state) % ALL as u64) as u32).collect();
        ids.dedup();
        let (call, first) = (random(&mut state) % 10, ids[0]);
        let gives = pinned.len() == 2;
        let said = [0, 1].map(|m| {
            let (made, store) = &mut both[m];
            let mut n = 0;
            match call {
                0..=3 => {
                    n = store.get(&ids).unwrap();
                    ids.iter().for_each(|&id| made.check(store, id));
                }
                4 => {
                    n = store.ask(&ids).unwrap();
                    store.wait(&ids).unwrap();
                    ids.iter().for_each(|&id| made.check(store, id));
                }
                5 => store.prefetch(&ids).unwrap(),
                6 => store.prefetch_from(&ids.iter().map(|&id| (id, Some(packed[m][id as usize].as_ptr()))).collect::<Vec<_>>()).unwrap(),
                7 => store.touch(&ids),
                8 => store.token(),
                _ if gives => store.give(pinned[0]),
                _ => {
                    store.get(&[first]).unwrap();
                    store.pin(first).unwrap();
                }
            }
            pinned.iter().skip((call == 9 && gives) as usize).for_each(|&id| made.check(store, id));
            (n, held(store), store.read_ahead, store.from_vram)
        });
        assert_eq!(said[0], said[1], "step {step}, call {call}");
        if call == 9 {
            if gives {
                pinned.remove(0);
            } else if !pinned.contains(&first) {
                pinned.push(first);
            }
        }
    }
    for (made, store) in &mut both {
        store.settled().unwrap();
        assert!(store.from_vram > 20 && store.read_ahead[1] > 20);
        held(store).iter().for_each(|&id| made.check(store, id));
    }
}

/// An expert that comes back from VRAM's layout is not read: here the memory holds other weights than the file, and RAM
/// has those until the expert is read again.
#[test]
fn an_expert_comes_back_from_vrams_layout() {
    let (made, what) = Made::write("experts-back", false, 0);
    let (other, _) = {
        let (mut other, what) = Made::write("experts-back-other", false, 0);
        let mut state = 5;
        (0..3).for_each(|l| [1, 2].iter().for_each(|&p| other.tensors[l][p] = weights(kind(l, p), EXPERTS * size(l, p), &mut state)));
        (other, what)
    };
    let mut store = open(what, 4);
    let there = Rc::new(Cell::new(false));
    let asked = there.clone();
    store.copies_from(Box::new(move || asked.get()));
    // One of each layer. The store's clock has to have begun: before its first call every slot is as old as the one just
    // filled, and the second expert would take the first one's place and wait for its bytes.
    store.touch(&[]);
    let ids = [3, 8, 17];
    let places: Vec<Vec<u8>> = ids.iter().map(|&id| other.packed(id)).collect();
    store.prefetch_from(&ids.iter().zip(&places).map(|(&id, place)| (id, Some(place.as_ptr()))).collect::<Vec<_>>()).unwrap();
    assert!(ids.iter().all(|&id| store.holds(id) && !store.arrived(id)));
    assert!(!store.copy_some(1 << 20), "the memory does not hold them yet");
    there.set(true);
    // The first in pieces that end inside a matrix: 1,024 blocks of 256 weights, 100 a call.
    for piece in 1..=11 {
        assert!(store.copy_some(800));
        assert_eq!(store.arrived(3), piece == 11);
    }
    other.check(&store, 3);
    // The second by who waits for it, the third with all.
    assert_eq!(store.get(&[8]).unwrap(), 0);
    other.check(&store, 8);
    store.copy_all();
    other.check(&store, 17);
    assert_eq!((store.from_vram, read(&store)), (3, 0));
    // One without a place is read; and one that left RAM is read when it is asked for again.
    store.prefetch_from(&[(0, None)]).unwrap();
    store.get(&[0, 1, 2]).unwrap();
    assert_eq!(held(&store), [0, 1, 2, 8]);
    store.get(&[3]).unwrap();
    [0, 1, 2, 3].iter().for_each(|&id| made.check(&store, id));
    assert_eq!(read(&store), 4 * bytes_of(0));
}

/// Slots that keep only their expert's pages: two regions a slot follow the experts that come and go, from the files and from VRAM's layout.
#[test]
fn two_matrices_at_their_own_sizes() {
    let (made, what) = Made::write("experts-rooms", false, 0);
    // Room for the six of the largest layer and one more, of 36 pages.
    let mut store = Store::open_as(Experts { rooms: Rooms::Own, ..what }, (6 * (UP + DOWN) + 36) * PAGE, None).unwrap();
    assert_eq!((store.slots, store.rooms.len(), store.slot_bytes()), (7, 7, (UP + DOWN) * PAGE));
    store.copies_from(Box::new(|| true));
    let pages = |id: u32| [0, [UP, UP, 12][id as usize / EXPERTS] * PAGE, [UP, DOWN, UP][id as usize / EXPERTS] * PAGE];
    let mut state = 9;
    for step in 0..200 {
        let ids: Vec<u32> = (0..2).map(|k| ((random(&mut state) % 9) * 2 + k) as u32).collect();
        if step % 3 == 0 {
            let packed: Vec<Vec<u8>> = ids.iter().map(|&id| made.packed(id)).collect();
            store.prefetch_from(&ids.iter().zip(&packed).map(|(&id, p)| (id, Some(p.as_ptr()))).collect::<Vec<_>>()).unwrap();
            store.copy_all();
        }
        store.get(&ids).unwrap();
        for id in ids {
            made.check(&store, id);
            assert_eq!(store.rooms[store.slot_of[id as usize] as usize], pages(id), "step {step}, expert {id}");
        }
    }
    assert!(store.from_vram > 20);
}

/// A store that holds as many experts as fit: of the smallest more than of the largest, never more bytes than it was opened with, with
/// every byte right, some pinned, some given away and some of its RAM lent for a while; and what it holds follows from the calls alone.
#[test]
fn as_many_experts_as_fit() {
    let each = [2 * UP, UP + DOWN, UP + 12].map(|pages| pages * PAGE);
    let bytes = 7 * each[1];
    let open = |name: &str| {
        let (made, what) = Made::write(name, false, 0);
        let mut store = Store::open_as(Experts { rooms: Rooms::Filled, ..what }, bytes, None).unwrap();
        store.copies_from(Box::new(|| true));
        (made, store)
    };
    let (made, mut store) = open("experts-filled");
    let size = |id: u32| each[id as usize / EXPERTS];
    let taken = |store: &Store| held(store).into_iter().map(size).sum::<usize>();
    // Room for seven of the largest whichever they are, and for eight with the smallest among them.
    assert_eq!((store.slots, store.unpinned(), store.holds_about()), (8, 7, 8));
    let order: Vec<u32> = (0..ALL).collect();
    let last = store.last_that_fit(&order);
    assert!(order[order.len() - last..].iter().map(|&id| size(id)).sum::<usize>() <= bytes && order[order.len() - last - 1..].iter().map(|&id| size(id)).sum::<usize>() > bytes);
    store.get(&order[order.len() - last..]).unwrap();
    assert_eq!(held(&store).len(), last, "all of them at once");
    // A twin that is given the same calls.
    let (_, mut other) = open("experts-filled-twin");
    other.get(&order[order.len() - last..]).unwrap();
    let packed: Vec<Vec<u8>> = (0..ALL).map(|id| made.packed(id)).collect();
    let (mut state, mut pinned, mut most) = (91, None::<u32>, 0);
    for step in 0..1500 {
        if step == 500 {
            [&mut store, &mut other].into_iter().for_each(|s| s.keep_by_worth(40));
        }
        let ids: Vec<u32> = (0..3).map(|k| ((random(&mut state) % 6) * 3 + k) as u32).collect();
        let call = random(&mut state) % 9;
        for s in [&mut store, &mut other] {
            match call {
                0..=3 => {
                    s.get(&ids).unwrap();
                    ids.iter().for_each(|&id| made.check(s, id));
                }
                4 => {
                    s.prefetch_from(&ids.iter().map(|&id| (id, Some(packed[id as usize].as_ptr()))).collect::<Vec<_>>()).unwrap();
                    s.copy_all();
                }
                5 => s.token(),
                6 => match pinned {
                    Some(id) if step % 2 == 0 => s.give(id),
                    Some(id) => s.unpin(id),
                    None => {
                        s.get(&ids[..1]).unwrap();
                        s.pin(ids[0]).unwrap();
                    }
                },
                7 => assert!(s.lend(each[0]).unwrap() <= bytes / 4),
                _ => assert_eq!(s.take_back(), 0),
            }
        }
        if call == 6 {
            pinned = if pinned.is_none() { Some(ids[0]) } else { None };
        }
        assert_eq!(held(&store), held(&other), "step {step}");
        assert!(taken(&store) <= store.taken && store.taken <= store.budget && store.budget + store.lent_bytes == bytes, "step {step}: {} of {}", store.taken, store.budget);
        assert_eq!(store.taken, (0..store.slots).map(|s| store.rooms[s].iter().sum::<usize>()).sum::<usize>());
        most = most.max(held(&store).len());
        pinned.iter().for_each(|&id| made.check(&store, id));
    }
    store.settled().unwrap();
    held(&store).into_iter().for_each(|id| made.check(&store, id));
    assert!(most >= 8, "{most} at the most");
}

/// What a store that is not full says it lent it gave: experts leave for it though there was room for more.
#[test]
fn what_is_lent_goes() {
    let each = [2 * UP, UP + DOWN, UP + 12].map(|pages| pages * PAGE);
    let (made, what) = Made::write("experts-lent", false, 0);
    let mut store = Store::open_as(Experts { rooms: Rooms::Filled, ..what }, 24 * each[1], None).unwrap();
    let all_of_them: Vec<u32> = (0..ALL).collect();
    store.get(&all_of_them).unwrap();
    let (all, before) = (store.budget, store.taken);
    assert!(before < all * 3 / 4, "{before} bytes of {all}");
    let lent = store.lend(each[0]).unwrap();
    assert!(lent >= each[0] && before - store.taken >= lent, "{lent} said, {} gone", before - store.taken);
    // No more than a quarter of what there was, in however many calls.
    let more: usize = (0..9).map(|_| store.lend(each[0]).unwrap()).sum();
    assert!(lent + more <= before / 4 && store.taken >= before / 2, "{more} more");
    held(&store).into_iter().for_each(|id| made.check(&store, id));
    assert_eq!((store.take_back(), store.budget, store.lent_bytes), (0, all, 0));
    store.get(&all_of_them).unwrap();
    assert_eq!(store.taken, before);
}

#[test]
fn a_pinned_expert_stays_until_it_is_given() {
    let (made, what) = Made::write("experts-pin", false, 0);
    let mut store = open(what, 4);
    store.prefetch(&[9]).unwrap();
    store.pin(9).unwrap();
    let at = store.matrix(9, 1).as_ptr();
    for id in 0..8 {
        store.get(&[id]).unwrap();
        made.check(&store, 9);
    }
    assert_eq!(store.matrix(9, 1).as_ptr(), at);
    assert_eq!(held(&store), [5, 6, 7, 9]);
    // Given away, its slot is the next one filled, though 5 is unused longer than it was.
    store.give(9);
    assert_eq!(held(&store), [5, 6, 7]);
    store.get(&[12]).unwrap();
    assert_eq!(held(&store), [5, 6, 7, 12]);
    made.check(&store, 12);
}

/// What is lent of the store's RAM: the slots unused the longest, a quarter at most, never a pinned one; meanwhile the others take every
/// expert, and taken back they are the first that are filled.
#[test]
fn ram_is_lent_and_taken_back() {
    let (made, what) = Made::write("experts-lent", false, 0);
    let mut store = open(what, 9);
    let one = store.slot_bytes();
    store.get(&(0..9).collect::<Vec<_>>()).unwrap();
    store.pin(0).unwrap();
    store.get(&[1]).unwrap();
    // 2 and 3 are the longest unused of those that may go.
    assert_eq!(store.lend(one + 1).unwrap(), 2 * one);
    assert_eq!((held(&store), store.unpinned()), (vec![0, 1, 4, 5, 6, 7, 8], 6));
    assert_eq!((store.lend(9 * one).unwrap(), store.unpinned()), (0, 6), "a quarter of nine slots is lent already");
    for id in 9..18 {
        store.get(&[id]).unwrap();
        made.check(&store, id);
        made.check(&store, 0);
    }
    assert_eq!(held(&store), [0, 12, 13, 14, 15, 16, 17]);
    assert_eq!((store.take_back(), store.take_back(), store.unpinned()), (0, 0, 8));
    store.get(&[2, 3]).unwrap();
    assert_eq!(held(&store), [0, 2, 3, 12, 13, 14, 15, 16, 17]);
    (0..ALL).filter(|&id| store.holds(id)).collect::<Vec<_>>().into_iter().for_each(|id| made.check(&store, id));
    // Lent with a read on its way into the slot, and given up at the end while it is lent.
    store.prefetch(&[4]).unwrap();
    assert_eq!(store.lend(one).unwrap(), one);
}

/// A matrix is there as soon as its own read is done, whichever comes first; and a form that the caller gives an expert is
/// forgotten with it.
#[test]
fn what_of_an_expert_is_there() {
    let (made, what) = Made::write("experts-there", false, 0);
    let mut store = open(what, 4);
    let mut halves = 0;
    for turn in 0..60 {
        let id = turn % 12;
        assert_eq!(store.ask(&[id]).unwrap(), 1, "RAM has room for four and each of twelve comes in turn");
        while !store.arrived(id) {
            store.look().unwrap();
            for part in 1..3 {
                if store.there(id, part) {
                    assert!(store.matrix_there(id, part) == made.matrix(id, part));
                    halves += !store.arrived(id) as usize;
                }
            }
            store.wait_on(&[id]).unwrap();
        }
        store.wait_on(&[id]).unwrap(); // nothing to wait for
        made.check(&store, id);
        assert!(!store.formed(id));
        assert_eq!(store.place(id, 2) as *const u8, store.matrix(id, 2).as_ptr());
        store.form(id, 2);
        assert!(store.formed(id));
    }
    assert!(halves > 0, "never one of the two alone");
    assert!(store.unpinned() == 4);
    store.pin(11).unwrap();
    assert!(store.unpinned() == 3);
}

/// A file that ends before an expert does: the call that waits for it says so, RAM does not hold it, and the store goes on
/// with the others. Its second file is short of one and a half experts' downs.
#[test]
fn a_read_that_fails() {
    let short = size(2, 2) * 3 / 2;
    let (made, what) = Made::write("experts-cut", false, short);
    let mut store = open(what, 8);
    store.get(&[14, 15]).unwrap();
    for id in [17, 16, 17] {
        let e = store.get(&[id]).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnexpectedEof, "{e}");
        store.settled().unwrap();
        assert!(!store.holds(id));
    }
    // Asked for with one that is whole: whichever read ends first, the one is an error and the other is there.
    assert!(store.get(&[13, 16]).is_err());
    store.settled().unwrap();
    assert_eq!(held(&store), [13, 14, 15]);
    // Read ahead, its error is that of a later call, one for each read that failed; then the store is as it was.
    store.prefetch(&[16, 17]).unwrap();
    assert!(store.settled().is_err() && store.settled().is_err());
    store.settled().unwrap();
    // Eight slots, of which the failed reads took one each: 14, unused the longest, made room for the last.
    assert_eq!(held(&store), [13, 15]);
    assert_eq!(store.get(&[13, 14, 0]).unwrap() + store.get(&[12]).unwrap(), 3);
    [0, 12, 13, 14].iter().for_each(|&id| made.check(&store, id));
}

/// Whatever is called, in whatever order, on a file that ends inside layer 2's ups: of its experts no down can be read and of
/// the last two no up either. After each error the store settles, every slot and its expert name each other, nothing is on
/// its way, and what RAM holds is what was written.
#[test]
fn any_calls_on_a_file_cut_short() {
    any_calls("experts-any", |what| open(what, 6));
}

/// The same of a store that holds as many experts as fit: it never has more bytes than it was given.
#[test]
fn any_calls_where_as_many_fit() {
    any_calls("experts-any-filled", |what| Store::open_as(Experts { rooms: Rooms::Filled, ..what }, 6 * (UP + DOWN) * PAGE, None).unwrap());
}

/// Bytes lent while reads that fail are on their way into the slots that go: the call is an error, and the bytes are the system's
/// all the same, so that the store holds no more than it has left. (On a slow drive the calls above came to this by chance.)
#[test]
fn bytes_lent_behind_a_read_that_fails() {
    let (made, what) = Made::write("experts-lent-cut", false, 6 * size(2, 2) + 3 * PAGE + size(2, 1));
    let mut store = Store::open_as(Experts { rooms: Rooms::Filled, ..what }, 14 * (UP + DOWN) * PAGE, None).unwrap();
    let (bad, good): (Vec<u32>, Vec<u32>) = (0..ALL).partition(|&id| store.get(&[id]).is_err());
    assert!(bad.len() > 1 && good.len() > 10, "{bad:?}");
    while store.settled().is_err() {}
    (0..store.slots).filter(|&s| store.owner[s] != super::NONE).map(|s| store.owner[s]).collect::<Vec<_>>().into_iter().for_each(|id| {
        store.pin(id).unwrap();
        store.give(id);
    });
    // The first in are the first to go, and thirteen of the fourteen there is room for are more than what has to stay.
    store.prefetch(&[&bad[..2], &good[..11]].concat()).unwrap();
    let before = store.taken;
    assert!(store.lend(before).is_err());
    assert!(store.taken <= store.budget && store.taken < before, "{} bytes of {}, {before} before", store.taken, store.budget);
    while store.settled().is_err() {}
    assert_eq!(store.take_back(), 0);
    store.get(&good[..11]).unwrap();
    held(&store).iter().for_each(|&id| made.check(&store, id));
}

fn any_calls(name: &str, open: impl Fn(Experts) -> Store) {
    let (made, what) = Made::write(name, false, 6 * size(2, 2) + 3 * PAGE + size(2, 1));
    let mut store = open(what);
    store.copies_from(Box::new(|| true));
    let packed: Vec<Vec<u8>> = (0..ALL).map(|id| made.packed(id)).collect();
    let (mut state, mut pinned, mut kept, mut errors) = (4242, None, false, 0);
    for step in 0..3000 {
        if step == 1500 {
            store.keep_by_worth(40);
            kept = false;
        }
        let mut ids: Vec<u32> = (0..3).map(|_| (random(&mut state) % ALL as u64) as u32).collect();
        ids.sort_unstable();
        ids.dedup();
        let from: Vec<(u32, Option<*const u8>)> = ids.iter().map(|&id| (id, (id % 3 > 0).then_some(packed[id as usize].as_ptr()))).collect();
        let done = match random(&mut state) % if store.budget > 0 { 16 } else { 14 } {
            0..=3 => store.get(&ids).map(|_| ids.iter().for_each(|&id| made.check(&store, id))),
            4 => store.prefetch(&ids),
            5 => store.prefetch_from(&from),
            6 => {
                store.hold_behind(step % 2 == 0);
                store.prefetch_behind(&from)
            }
            7 => {
                store.touch(&ids);
                store.token();
                Ok(())
            }
            8 => {
                store.age(&ids);
                Ok(())
            }
            9 => {
                store.copy_some(500);
                Ok(())
            }
            10 if pinned.is_none() => store.get(&ids[..1]).and_then(|_| store.pin(ids[0])).map(|_| pinned = Some(ids[0])),
            11 => {
                pinned.take().into_iter().for_each(|id| store.give(id));
                Ok(())
            }
            // As its callers do: nothing on its way, and what was pinned still where it was.
            12 if pinned.is_none() => store.settled().map(|_| {
                store.keep();
                kept = true;
            }),
            13 if pinned.is_none() && kept => store.restore().map(|_| ()),
            14 if store.budget > 0 => store.lend(PAGE * (1 + step % 50)).map(|_| ()),
            15 => {
                assert_eq!(store.take_back(), 0);
                Ok(())
            }
            _ => store.settled(),
        };
        if done.is_err() {
            errors += 1;
            while store.settled().is_err() {}
            assert!(store.pending.iter().all(|&n| n == 0) && store.copies.is_empty());
            held(&store).iter().for_each(|&id| made.check(&store, id));
        }
        pinned.iter().for_each(|&id| made.check(&store, id));
        let owned: Vec<u32> = (0..store.slots).filter(|&s| store.owner[s] != super::NONE).inspect(|&s| assert_eq!(store.slot_of[store.owner[s] as usize], s as u32, "step {step}")).map(|s| store.owner[s]).collect();
        assert_eq!(owned.len(), held(&store).len(), "step {step}");
        assert!(store.taken <= store.budget, "step {step}: {} bytes of {}", store.taken, store.budget);
    }
    assert!(errors > 300 && store.from_vram > 300, "{errors} errors, {} from VRAM's layout", store.from_vram);
}

/// Every packing an up or a down can be in, each with another beside it, comes back from VRAM's layout as the file has it:
/// those too whose blocks take other bytes there than in the file.
#[test]
fn every_packing_comes_back_from_vrams_layout() {
    let (path, mut state) = (dir("experts-packings").join("one"), 3);
    for (k, up) in Kq::ALL.into_iter().enumerate() {
        let down = Kq::ALL[(k + 4) % Kq::ALL.len()];
        let [a, b] = [up, down].map(|kq| weights(kq, 2 * COLS * FF / 256 * kq.block_bytes(), &mut state));
        let (first, second) = (4064 + 32 * k, (4064 + 32 * k + a.len()).next_multiple_of(32));
        let mut bytes = vec![0; second];
        bytes[first..][..a.len()].copy_from_slice(&a);
        bytes.extend(&b);
        std::fs::write(&path, bytes).unwrap();
        let place = |packing, offset: usize| Some(Place { packing: Packing::Kq(packing), file: 0, offset: offset as u64 });
        let what = Experts { experts: 2, per_token: 1, cols: COLS, ff: FF, act: None, rooms: Rooms::Largest, files: vec![path.clone()], places: vec![[None, place(up, first), place(down, second)]] };
        let mut store = Store::open_as(what, 1 << 20, None).unwrap();
        store.copies_from(Box::new(|| true));
        let same = |store: &Store| (0..2).all(|e| [(1, &a), (2, &b)].iter().all(|&(part, all)| store.matrix(e, part) == &all[e as usize * all.len() / 2..][..all.len() / 2]));
        store.get(&[0, 1]).unwrap();
        assert!(same(&store), "{} and {} from the file", up.name(), down.name());
        let mut packed = vec![vec![0; store.expert_bytes()]; 2];
        for (e, to) in packed.iter_mut().enumerate() {
            pack_two([1, 2].map(|p| (store.matrix(e as u32, p), store.kinds[0][p])), COLS, FF, to).unwrap();
        }
        for e in 0..2 {
            store.pin(e).unwrap();
            store.give(e);
        }
        // Safety: the store's own RAM, which holds no expert now and which no read or copy is on its way into.
        unsafe { std::ptr::write_bytes(store.ram, 0x55, store.slots * store.slot_bytes()) };
        store.prefetch_from(&[(1, Some(packed[1].as_ptr())), (0, Some(packed[0].as_ptr()))]).unwrap();
        while store.copy_some(8 * 77) {}
        assert!(same(&store) && store.from_vram == 2, "{} and {} from VRAM's layout", up.name(), down.name());
    }
}

/// What the engine cannot compute is refused before RAM is taken, in words that name the file.
#[test]
fn sizes_that_are_no_whole_blocks() {
    for change in [|w: &mut Experts| w.cols = 96, |w: &mut Experts| w.ff = 4000, |w: &mut Experts| w.per_token = 7] {
        let (_, mut what) = Made::write("experts-sizes", false, 0);
        change(&mut what);
        let said = Store::open_as(what, 1 << 30, None).err().unwrap().to_string();
        assert!(said.contains("part-0") && said.contains("6 experts a layer of "), "{said}");
    }
}

/// A small file of the architecture: an expert as the store hands it out gives the same product as in VRAM's layout.
#[test]
fn a_small_models_experts() {
    use crate::lanes::{product_all, Kind::Mxfp4, Matrix};
    let path = dir("experts-small").join("small.gguf");
    tiny::write(&path, 6, 3);
    let g = crate::gguf::read(&path).unwrap();
    let shape = Shape::of(&g).unwrap();
    let whole = std::fs::read(&path).unwrap();
    let mut store = Store::open_as(shape.experts(&g), 1 << 22, None).unwrap();
    let m = shape.moe;
    assert_eq!((store.layers, store.expert_bytes() as u64), (3, ledger::largest_expert(&shape)));
    let x: Vec<f32> = (0..m.latent).map(|i| (i as f32 * 0.7).sin()).collect();
    for id in 0..36 {
        store.get(&[id]).unwrap();
        let (s, e) = (id as usize / m.experts, id as usize % m.experts);
        let mut packed = vec![0; store.expert_bytes()];
        pack_two([1, 2].map(|p| (store.matrix(id, p), store.kinds[s][p])), store.cols, store.ff, &mut packed).unwrap();
        let mut at = 0;
        for (part, tensor, rows, cols) in [(1, 0, m.ff, m.latent), (2, 1, m.latent, m.ff)] {
            let bytes = store.matrix(id, part);
            let offset = g.tensors[&shape.expert_tensors(s)[tensor].name].offset as usize;
            assert!(*bytes == whole[offset + e * bytes.len()..][..bytes.len()]);
            let (mut stored, mut split) = (vec![0f32; rows], vec![1f32; rows]);
            product_all(&Matrix::stored(Mxfp4, rows, cols, bytes), 1, &x[..cols], &mut stored, false);
            product_all(&Matrix::split(Mxfp4, rows, cols, &packed[at..][..bytes.len()]), 1, &x[..cols], &mut split, false);
            assert!(stored == split && stored.iter().any(|v| *v != 0.0), "expert {id}, part {part}");
            at += bytes.len();
        }
    }
}

/// Experts of the real file, from both of its parts, against its bytes read another way.
#[test]
fn the_real_files_experts() {
    let Some(path) = shape::real_file() else { return };
    let g = crate::gguf::read(&path).unwrap();
    let shape = Shape::nano();
    let mut store = Store::open_as(shape.experts(&g), 1 << 26, None).unwrap();
    assert_eq!((store.layers, store.slot_bytes(), store.expert_bytes() as u64), (28, 3_350_528, ledger::largest_expert(&shape)));
    let ids = [0, 5 * 512 + 511, 25 * 512 + 511, 26 * 512, 27 * 512 + 511];
    assert_eq!(store.get(&ids).unwrap(), 5);
    for id in ids {
        for (part, tensor) in [1, 2].into_iter().zip(shape.expert_tensors(id as usize / 512)) {
            let (t, bytes) = (&g.tensors[&tensor.name], store.matrix(id, part));
            let mut same = vec![0; 1_671_168];
            let mut file = std::fs::File::open(&t.file).unwrap();
            file.seek(SeekFrom::Start(t.offset + id as u64 % 512 * 1_671_168)).unwrap();
            file.read_exact(&mut same).unwrap();
            assert!(bytes == same, "expert {id}, part {part}");
        }
    }
}

/// A run's uses that name the first layers alone: every number is the one that a token after another leaves, and the experts of the layer
/// behind them fade like the others.
#[test]
fn the_uses_of_a_run_of_the_first_layers() {
    let (_, what) = Made::write("experts-uses", false, 0);
    let mut store = open(what, 9);
    store.keep_by_worth(3);
    store.get(&[0, 3, 5, 7, 8, 12, 13, 16]).unwrap();
    let mut state = 5;
    for (tokens, layers) in [(1, 2), (4, 2), (1, 3), (3, 1), (0, 2), (2, 3)] {
        let routed: Vec<u32> = (0..tokens * layers).flat_map(|_| { let e = random(&mut state) as u32 % 6; [e, (e + 1) % 6] }).collect();
        store.touch(&[13, 16]); // as the passes that use the last layer do
        let before = store.touched();
        store.touch_run(tokens, &routed, None);
        let run = store.touched();
        store.touched_back(before);
        for token in routed.chunks(layers * 2) {
            store.touch(&token.iter().enumerate().map(|(i, e)| (i / 2 * EXPERTS) as u32 + e).collect::<Vec<_>>());
            store.token();
        }
        let alone = store.touched();
        assert!(alone.0 == run.0 && alone.1 == run.1 && alone.2.unwrap().same(&run.2.unwrap()), "{tokens} tokens of {layers} layers");
    }
}
