//! Window where the user places points on the image for a point-prompted plugin (SAM).
//! Left click: positive point (selects). Right click or Shift+click: negative point (excludes).

use core_contracts::point_picker::{self, PickRequest, PickedPoint};
use tokio::sync::oneshot;

struct Session {
    title: String,
    hint: String,
    texture: egui::TextureHandle,
    img_size: [f32; 2],
    points: Vec<PickedPoint>,
    reply: Option<oneshot::Sender<Option<Vec<PickedPoint>>>>,
}

#[derive(Default)]
pub struct PointPickerUi {
    session: Option<Session>,
    wake_set: bool,
}

enum Outcome {
    None,
    Done,
    Cancel,
}

impl PointPickerUi {
    /// Call once per UI frame. Opens the window when a plugin asks for points.
    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.wake_set {
            self.wake_set = true;
            let wake_ctx = ctx.clone();
            point_picker::set_wake(move || wake_ctx.request_repaint());
        }
        if self.session.is_none() {
            if let Some(req) = point_picker::try_next_request() {
                self.session = Some(Self::open(ctx, req));
            }
        }
        let Some(session) = self.session.as_mut() else {
            return;
        };

        let viewport_id = egui::ViewportId::from_hash_of("companion_point_picker");
        let vp = egui::ViewportBuilder::default()
            .with_app_id("photocraft-companion")
            .with_title(&session.title)
            .with_inner_size([760.0, 720.0])
            .with_min_inner_size([420.0, 420.0])
            .with_resizable(true);

        let outcome = ctx.show_viewport_immediate(viewport_id, vp, |sub_ui, _class| {
            if sub_ui.ctx().input(|i| i.viewport().close_requested()) {
                return Outcome::Cancel;
            }
            Self::draw(sub_ui, session)
        });

        match outcome {
            Outcome::None => {}
            Outcome::Done => {
                if let Some(mut s) = self.session.take() {
                    if let Some(reply) = s.reply.take() {
                        let _ = reply.send(Some(s.points));
                    }
                }
            }
            Outcome::Cancel => {
                if let Some(mut s) = self.session.take() {
                    if let Some(reply) = s.reply.take() {
                        let _ = reply.send(None);
                    }
                }
            }
        }
    }

    fn open(ctx: &egui::Context, req: PickRequest) -> Session {
        let (w, h) = (req.image.width() as usize, req.image.height() as usize);
        let color = egui::ColorImage::from_rgba_unmultiplied([w, h], req.image.as_raw());
        let texture = ctx.load_texture("point_picker_image", color, egui::TextureOptions::LINEAR);
        Session {
            title: req.title,
            hint: req.hint,
            texture,
            img_size: [w as f32, h as f32],
            points: Vec::new(),
            reply: Some(req.reply),
        }
    }

    fn draw(root: &mut egui::Ui, s: &mut Session) -> Outcome {
        let mut outcome = Outcome::None;
        egui::CentralPanel::default().show(root, |ui| {
            ui.label(&s.hint);
            ui.label(
                "Linksklick: positiver Punkt (auswählen). Rechtsklick oder Shift+Klick: negativer Punkt (ausschließen).",
            );
            ui.add_space(6.0);

            let avail = ui.available_size();
            let bottom = 48.0;
            let max_w = avail.x.max(100.0);
            let max_h = (avail.y - bottom).max(100.0);
            let scale = (max_w / s.img_size[0]).min(max_h / s.img_size[1]);
            let size = egui::vec2(s.img_size[0] * scale, s.img_size[1] * scale);

            let response = ui.add(
                egui::Image::new(&s.texture)
                    .fit_to_exact_size(size)
                    .sense(egui::Sense::click()),
            );
            let origin = response.rect.min;
            let to_image = |pos: egui::Pos2| -> (f32, f32) {
                (
                    ((pos.x - origin.x) / scale).clamp(0.0, s.img_size[0] - 1.0),
                    ((pos.y - origin.y) / scale).clamp(0.0, s.img_size[1] - 1.0),
                )
            };

            let shift = ui.input(|i| i.modifiers.shift);
            if response.clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let (x, y) = to_image(pos);
                    s.points.push(PickedPoint { x, y, positive: !shift });
                }
            } else if response.secondary_clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let (x, y) = to_image(pos);
                    s.points.push(PickedPoint { x, y, positive: false });
                }
            }

            let painter = ui.painter_at(response.rect);
            for p in &s.points {
                let center = origin + egui::vec2(p.x * scale, p.y * scale);
                let color = if p.positive {
                    egui::Color32::from_rgb(40, 220, 60)
                } else {
                    egui::Color32::from_rgb(230, 60, 60)
                };
                painter.circle_filled(center, 5.0, color);
                painter.circle_stroke(center, 5.0, egui::Stroke::new(1.5, egui::Color32::BLACK));
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let enough = !s.points.is_empty();
                if ui
                    .add_enabled(enough, egui::Button::new("Masken erstellen"))
                    .clicked()
                {
                    outcome = Outcome::Done;
                }
                if ui.button("Punkte löschen").clicked() {
                    s.points.clear();
                }
                if ui.button("Abbrechen").clicked() {
                    outcome = Outcome::Cancel;
                }
                ui.label(format!("{} Punkt(e)", s.points.len()));
            });
        });
        outcome
    }
}
