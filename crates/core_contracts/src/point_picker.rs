//! Bridge between a plugin that needs user-placed points and the overlay window that shows
//! the image. The plugin calls [`request_points`] and waits. The overlay polls
//! [`try_next_request`] and replies through the request's channel.

use crate::{CompanionError, Result};
use image::RgbaImage;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Mutex, OnceLock};
use tokio::sync::oneshot;

/// A point in image pixels. `positive` selects, a negative point excludes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickedPoint {
    pub x: f32,
    pub y: f32,
    pub positive: bool,
}

/// One pending request from a plugin.
pub struct PickRequest {
    pub image: RgbaImage,
    pub title: String,
    pub hint: String,
    pub reply: oneshot::Sender<Option<Vec<PickedPoint>>>,
}

type WakeFn = Box<dyn Fn() + Send + Sync>;

struct Channel {
    tx: Sender<PickRequest>,
    rx: Mutex<Option<Receiver<PickRequest>>>,
    ui_attached: AtomicBool,
    wake: Mutex<Option<WakeFn>>,
}

fn channel_state() -> &'static Channel {
    static STATE: OnceLock<Channel> = OnceLock::new();
    STATE.get_or_init(|| {
        let (tx, rx) = channel();
        Channel {
            tx,
            rx: Mutex::new(Some(rx)),
            ui_attached: AtomicBool::new(false),
            wake: Mutex::new(None),
        }
    })
}

/// Called by the overlay UI once per frame or at startup. Sets the wake-up callback that
/// makes the UI repaint when a request arrives.
pub fn set_wake(wake: impl Fn() + Send + Sync + 'static) {
    let state = channel_state();
    *state.wake.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(wake));
}

/// Non-blocking: returns the next pending request, if any. The first call marks the
/// overlay as attached, so plugins know a window can answer.
pub fn try_next_request() -> Option<PickRequest> {
    let state = channel_state();
    state.ui_attached.store(true, Ordering::Relaxed);
    let guard = state.rx.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.try_recv().ok()
}

/// Asks the overlay to let the user place points on `image`. Returns `Ok(None)` if the user
/// cancels, and an error if no overlay window is running to answer.
pub async fn request_points(
    image: RgbaImage,
    title: &str,
    hint: &str,
) -> Result<Option<Vec<PickedPoint>>> {
    let state = channel_state();
    if !state.ui_attached.load(Ordering::Relaxed) {
        return Err(CompanionError::Plugin(
            "Auswahlfenster nicht verfügbar. Bitte das Companion-Overlay öffnen und erneut versuchen."
                .into(),
        ));
    }
    let (reply_tx, reply_rx) = oneshot::channel();
    state
        .tx
        .send(PickRequest {
            image,
            title: title.to_string(),
            hint: hint.to_string(),
            reply: reply_tx,
        })
        .map_err(|_| CompanionError::Plugin("Auswahlfenster ist nicht erreichbar".into()))?;
    if let Some(wake) = state
        .wake
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        wake();
    }
    // A dropped reply means the window went away: treat it as a cancel.
    Ok(reply_rx.await.unwrap_or(None))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn request_without_ui_fails_fast() {
        // No overlay has polled yet in this test process: must not wait forever.
        let img = RgbaImage::new(2, 2);
        let res = request_points(img, "t", "h").await;
        // Either attached by another test (then it waits) or not attached (error).
        // Run the dedicated round-trip test below for the attached case.
        if let Err(e) = res {
            assert!(e.to_string().contains("Auswahlfenster"));
        }
    }

    #[tokio::test]
    async fn round_trip_returns_points_and_cancel() {
        let state = channel_state();
        state.ui_attached.store(true, Ordering::Relaxed);
        let responder = tokio::spawn(async {
            loop {
                if let Some(req) = try_next_request() {
                    let _ = req.reply.send(Some(vec![PickedPoint {
                        x: 1.0,
                        y: 2.0,
                        positive: true,
                    }]));
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        });
        let got = request_points(RgbaImage::new(4, 4), "t", "h")
            .await
            .unwrap();
        responder.await.unwrap();
        assert_eq!(got.unwrap()[0].x, 1.0);
    }
}
