//! Keyhole engine.
//!
//! - `gguf`: where each tensor sits in the model's file or files
//! - `lora`: with KEYHOLE_LORA, a LoRA adapter merged into the tensors it names as they load
//! - `mxfp4`: the CPU kernels that turn packed IQ4_NL and Q8_0 experts into dot products, the 3-bit form `--small-ram` keeps 4-bit experts in, and the layout the GPU reads packed weights in
//! - `kquants`: ggml's K-quants Q4_K, Q5_K and Q6_K, and IQ4_XS, and their products on the CPU; their GPU kernels and VRAM layout in `kquant_kernels`
//! - `kquant_grids`: the lookup tables of ggml's IQ packings, generated from llama.cpp's ggml-common.h by lab/make_grids.py
//! - `store`: experts in RAM, backed by the model file on the SSD
//! - `cpu`: the CPU's share of a layer
//! - `gpu`: the Vulkan device
//! - `step_shapes`: with KEYHOLE_STEP_SHAPES, other shapes for a step's and a short run's kernels
//! - `tune`: which kernel shapes a load takes (this card's tune, its family's, its maker's), and `engine tune`, which finds this card's own
//! - `search`: the search for a card's fastest shapes of a model's kernels, against the shapes a load takes without one
//! - `mma`: kernels on the card's matrix units, written as SPIR-V by the engine itself, for a long piece's products
//! - `kernels`: the GPU kernels of the experts in VRAM, and the layout of packed weights in VRAM
//! - `sampling`: the next token from the logits, from a seeded generator
//! - `tokenizer`: text to tokens
//! - `model`: what the server and `chat` ask of a model that runs
//! - `report`: a run's counters, and the lines the commands print of them
//! - `tiers`: which experts start in VRAM and in RAM, and which trade places later
//! - `qwen4`: Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4exp`): a token's step, a prompt's batch, the head; its GPU kernels in `qwen4_kernels`
//! - `qwen4_vision`: its vision encoder, a picture to the rows the text model reads
//! - `pixtral`: NemoChonk-Nano's vision encoder, its weights read from the drive for each new picture
//! - `vision`: what the vision encoders share: the picture file's kind, decoding, and how a picture stands in a prompt
//! - `nemo`: NemoChonk-Nano (`nemochonk`): the pass as a plan, carried out by the card or by its twin on the CPU; its GPU kernels, each beside its twin, in `nemo_kernels`
//! - `functions`: the functions that model is made of, as fixed lists of operations, for the GPU's text and the CPU
//! - `precise`: a kernel's text to one whose sums the driver may not change
//! - `lookup`: drafts copied from the context, for the models that check several tokens in a run
//! - `lanes`: products and experts on the CPU in the order of sums of those kernels
//! - `scores`: with KEYHOLE_SCORES, the router's best experts and their logits, written for a study
//! - `json`: JSON read and written
//! - `qwen`: Qwen's chat format, a conversation with tools into tokens and the model's reply out of them
//! - `mistral`: NemoChonk-Nano's chat format, the same two halves
//! - `prompt`: what the chat formats share in rendering a conversation
//! - `server`: the OpenAI chat-completions API over HTTP, and Anthropic's Messages API (`server/messages.rs`)
//! - `make`: the model files the app makes on this PC, written as llama.cpp's llama-quantize wrote them

#[cfg(all(unix, not(target_os = "linux")))]
compile_error!("the engine runs on Windows and Linux; other Unix systems have no port yet (the memory and file calls in store.rs are Linux's)");

pub mod reel;
pub mod cpu;
pub mod functions;
pub mod gguf;
pub mod gpu;
pub mod json;
pub mod kernels;
pub mod kquant_grids;
pub mod kquant_kernels;
pub mod kquant_many;
pub mod kquant_shared;
pub mod kquant_reads;
pub mod kquant_rows;
pub mod kquant_wide;
pub mod kquants;
pub mod lanes;
pub(crate) mod lookup;
pub mod lora;
pub mod make;
pub mod mistral;
pub mod mma;
pub mod model;
pub mod mxfp4;
pub mod nemo;
pub mod nemo_kernels;
#[cfg(windows)]
pub mod pdh;
pub mod pixtral;
pub mod precise;
mod prompt;
pub mod qwen;
pub mod qwen4;
pub mod qwen4_kernels;
pub mod qwen4_vision;
pub mod report;
pub mod sampling;
pub mod scores;
pub mod search;
pub mod server;
pub mod simd;
pub mod sources;
pub mod step_shapes;
pub mod store;
pub mod tokenizer;
pub mod tiers;
pub mod tune;
pub mod unroll;
pub mod vision;
