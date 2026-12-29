//! A sampler that lets a reasoning block's end tag only close an open block.
//!
//! The end tag cannot be sampled while no block is open: before the model
//! opens one, and after it closed (the model closed it, or the reasoning
//! budget forced it). A model cut off by the budget may otherwise go on
//! reasoning in its answer and close it a second time, or a model may write
//! the end tag without the start; the chat parser does not take either as
//! the end of reasoning, so the tag would reach the client as text.
//!
//! It works when both tags are single tokens; otherwise it is not used.

use llama_cpp_4::sampling::LlamaSampler;
use llama_cpp_4::token::LlamaToken;
use llama_cpp_sys_4::{
    llama_sampler, llama_sampler_i, llama_sampler_init, llama_token, llama_token_data_array,
};
use std::ffi::{c_char, c_void};

struct State {
    start: llama_token,
    end: llama_token,
    open: bool,
}

/// The sampler for a block opened by `start` and closed by `end`, or None
/// when either tag is longer than one token.
pub(super) fn sampler(start: &[LlamaToken], end: &[LlamaToken]) -> Option<LlamaSampler> {
    let ([start], [end]) = (start, end) else {
        return None;
    };
    Some(new(State {
        start: start.0,
        end: end.0,
        open: false,
    }))
}

fn new(state: State) -> LlamaSampler {
    // SAFETY: IFACE is a static whose functions only use `ctx` as the `State`
    // boxed here, which `free` releases; the engine never writes to IFACE.
    unsafe { LlamaSampler::from_raw(iface(), boxed(state)) }
}

fn iface() -> *mut llama_sampler_i {
    std::ptr::addr_of!(IFACE).cast_mut()
}

fn boxed(state: State) -> *mut c_void {
    Box::into_raw(Box::new(state)).cast::<c_void>()
}

/// # Safety
/// `smpl` is a sampler made by `new`.
unsafe fn state<'a>(smpl: *const llama_sampler) -> &'a mut State {
    &mut *(*smpl).ctx.cast::<State>()
}

unsafe extern "C" fn name(_: *const llama_sampler) -> *const c_char {
    c"reasoning-closed".as_ptr()
}

unsafe extern "C" fn accept(smpl: *mut llama_sampler, token: llama_token) {
    let state = state(smpl);
    if token == state.end {
        state.open = false;
    } else if token == state.start {
        state.open = true;
    }
}

unsafe extern "C" fn apply(smpl: *mut llama_sampler, cur: *mut llama_token_data_array) {
    let state = state(smpl);
    if state.open || (*cur).data.is_null() {
        return;
    }
    let data = std::slice::from_raw_parts_mut((*cur).data, (*cur).size);
    // Before any sampler reorders them, candidates are in token order.
    let at = usize::try_from(state.end)
        .ok()
        .filter(|&i| data.get(i).is_some_and(|d| d.id == state.end))
        .or_else(|| data.iter().position(|d| d.id == state.end));
    if let Some(i) = at {
        data[i].logit = f32::NEG_INFINITY;
    }
}

unsafe extern "C" fn reset(smpl: *mut llama_sampler) {
    state(smpl).open = false;
}

unsafe extern "C" fn clone(smpl: *const llama_sampler) -> *mut llama_sampler {
    let state = state(smpl);
    llama_sampler_init(
        iface(),
        boxed(State {
            start: state.start,
            end: state.end,
            open: state.open,
        }),
    )
}

unsafe extern "C" fn free(smpl: *mut llama_sampler) {
    drop(Box::from_raw((*smpl).ctx.cast::<State>()));
}

static IFACE: llama_sampler_i = llama_sampler_i {
    name: Some(name),
    accept: Some(accept),
    apply: Some(apply),
    reset: Some(reset),
    clone: Some(clone),
    free: Some(free),
    backend_init: None,
    backend_accept: None,
    backend_apply: None,
    backend_set_input: None,
    backend_reset: None,
    copy_state: None,
};
