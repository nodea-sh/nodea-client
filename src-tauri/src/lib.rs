// The app's library: the Tauri shell's own modules, plus the node's core from
// crates/nodea-node re-exported under the names the app has always used.
// `main.rs` is the Tauri shell on top: commands, tray and windows.
pub mod credential;
pub mod device_id;
pub mod devlog;
pub mod local_api;
pub mod login_launch;
pub mod power;
pub mod private_file;
pub mod token_store;
pub mod updater;

pub use nodea_node::{
    catalogue, download_rate, generations, memory, model_manager, node, node_capabilities,
    openai_request, p2p, proto, protocol, reconnect, reload, stage, status,
};
