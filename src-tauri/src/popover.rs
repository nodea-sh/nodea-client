// The menu-bar popover: a small borderless window under the tray icon that
// works like a native menu (src/pages/TrayPage.tsx). A left click on the
// icon toggles it; it hides when it loses focus. The right click keeps the
// native menu (build_tray in main.rs), which is also all Linux gets: its tray
// reports no clicks.

use std::sync::Mutex;
use std::time::{Duration, Instant};
#[cfg(target_os = "macos")]
use tauri::window::{Effect, EffectState, EffectsBuilder};
use tauri::{
    AppHandle, Manager, PhysicalPosition, Rect, WebviewUrl, WebviewWindow, WebviewWindowBuilder,
    WindowEvent,
};

pub const LABEL: &str = "tray";
const WIDTH: f64 = 280.0;
/// The page sets its own height once it has rendered (setSize).
const HEIGHT: f64 = 400.0;
/// Room between the icon and the popover, in logical pixels.
const GAP: f64 = 6.0;
/// The corners of a macOS menu-bar menu.
#[cfg(target_os = "macos")]
const CORNER_RADIUS: f64 = 10.0;
/// The click on the icon that hid an open popover (by taking its focus)
/// arrives just after the hide; it must not show it again.
const REOPEN_GUARD: Duration = Duration::from_millis(300);

#[derive(Default)]
pub struct PopoverState {
    hidden_at: Mutex<Option<Instant>>,
}

/// Shows the popover under the icon at `icon`, or hides it if it is open.
pub fn toggle(app: &AppHandle, icon: Rect) {
    let window = match app.get_webview_window(LABEL) {
        Some(window) => window,
        None => match build(app) {
            Ok(window) => window,
            Err(e) => {
                eprintln!("Could not open the tray popover: {e}");
                return;
            }
        },
    };

    if window.is_visible().unwrap_or(false) {
        hide(app);
        return;
    }
    let just_hidden = app
        .state::<PopoverState>()
        .hidden_at
        .lock()
        .unwrap()
        .is_some_and(|at| at.elapsed() < REOPEN_GUARD);
    if just_hidden {
        return;
    }

    place(&window, icon);
    let _ = window.show();
    let _ = window.set_focus();
}

pub fn hide(app: &AppHandle) {
    if let Some(window) = app.get_webview_window(LABEL) {
        let _ = window.hide();
        *app.state::<PopoverState>().hidden_at.lock().unwrap() = Some(Instant::now());
    }
}

/// Created on the first click, so the app does not run a second page until
/// the popover is wanted; kept (hidden) after that.
fn build(app: &AppHandle) -> tauri::Result<WebviewWindow> {
    let builder = WebviewWindowBuilder::new(app, LABEL, WebviewUrl::App("tray".into()))
        .title("Nodea")
        .inner_size(WIDTH, HEIGHT)
        .resizable(false)
        .decorations(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .visible_on_all_workspaces(true)
        .visible(false);
    // A native menu's look: the system's menu material behind a transparent
    // page, with rounded corners. Elsewhere the page draws a solid menu.
    #[cfg(target_os = "macos")]
    let builder = builder.transparent(true).effects(
        EffectsBuilder::new()
            .effect(Effect::Menu)
            .state(EffectState::Active)
            .radius(CORNER_RADIUS)
            .build(),
    );
    let window = builder.build()?;

    let handle = app.clone();
    window.on_window_event(move |event| {
        if let WindowEvent::Focused(false) = event {
            hide(&handle);
        }
    });
    Ok(window)
}

/// Centred under the icon when the tray is at the top of the screen (macOS),
/// above it when the taskbar is at the bottom (Windows), kept on screen.
fn place(window: &WebviewWindow, icon: Rect) {
    let scale = window.scale_factor().unwrap_or(1.0);
    let icon_pos = icon.position.to_physical::<f64>(scale);
    let icon_size = icon.size.to_physical::<f64>(scale);
    let Ok(size) = window.outer_size() else {
        return;
    };
    let (width, height) = (size.width as f64, size.height as f64);
    let gap = GAP * scale;

    let monitor = window
        .monitor_from_point(icon_pos.x, icon_pos.y)
        .ok()
        .flatten()
        .or_else(|| window.current_monitor().ok().flatten());

    let (x, y) = popover_origin(
        (icon_pos.x, icon_pos.y, icon_size.width, icon_size.height),
        (width, height),
        monitor.map(|m| {
            let (p, s) = (m.position(), m.size());
            (p.x as f64, p.y as f64, s.width as f64, s.height as f64)
        }),
        gap,
    );
    let _ = window.set_position(PhysicalPosition::new(x.round() as i32, y.round() as i32));
}

/// Where the popover's top-left corner goes, in physical pixels. `icon` and
/// `monitor` are (x, y, width, height).
fn popover_origin(
    icon: (f64, f64, f64, f64),
    popover: (f64, f64),
    monitor: Option<(f64, f64, f64, f64)>,
    gap: f64,
) -> (f64, f64) {
    let (ix, iy, iw, ih) = icon;
    let (pw, ph) = popover;
    let mut x = ix + iw / 2.0 - pw / 2.0;
    let Some((mx, my, mw, mh)) = monitor else {
        return (x, iy + ih + gap);
    };
    let tray_at_top = iy < my + mh / 2.0;
    let y = if tray_at_top {
        iy + ih + gap
    } else {
        iy - ph - gap
    };
    let margin = gap + 2.0;
    x = x.clamp(mx + margin, (mx + mw - pw - margin).max(mx + margin));
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: (f64, f64, f64, f64) = (0.0, 0.0, 3024.0, 1964.0);

    #[test]
    fn opens_centred_under_an_icon_in_the_menu_bar() {
        let (x, y) = popover_origin(
            (2000.0, 0.0, 44.0, 48.0),
            (680.0, 800.0),
            Some(SCREEN),
            12.0,
        );
        assert_eq!(x, 2022.0 - 340.0);
        assert_eq!(y, 60.0);
    }

    #[test]
    fn opens_above_an_icon_in_a_bottom_taskbar() {
        let (_, y) = popover_origin(
            (1700.0, 1900.0, 40.0, 40.0),
            (680.0, 800.0),
            Some(SCREEN),
            12.0,
        );
        assert_eq!(y, 1900.0 - 800.0 - 12.0);
    }

    #[test]
    fn stays_on_screen_next_to_the_right_edge() {
        let (x, _) = popover_origin(
            (3000.0, 0.0, 24.0, 48.0),
            (680.0, 800.0),
            Some(SCREEN),
            12.0,
        );
        assert_eq!(x, 3024.0 - 680.0 - 14.0);
    }
}
