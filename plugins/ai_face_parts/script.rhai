// AI Face Parts Mask: panel controller.
// Maps each checked face part to BiSeNet class ids (CelebAMask-HQ layout)
// and runs the plugin's "mask" sub-action with exactly those classes.

fn add_classes(classes, list) {
    for c in list {
        classes.push(c);
    }
}

fn on_state_changed(state) {
    if state["action_create_mask"] == true {
        state["action_create_mask"] = false;

        let classes = [];
        if state["part_background"] == true { add_classes(classes, [0]); }
        if state["part_skin"] == true { add_classes(classes, [1]); }
        if state["part_brows"] == true { add_classes(classes, [2, 3]); }
        if state["part_eyes"] == true { add_classes(classes, [4, 5]); }
        if state["part_nose"] == true { add_classes(classes, [10]); }
        if state["part_mouth"] == true { add_classes(classes, [11]); }
        if state["part_lips"] == true { add_classes(classes, [12, 13]); }
        if state["part_hair"] == true { add_classes(classes, [17]); }

        if classes.len() == 0 {
            // Nothing checked: do nothing instead of masking the whole image.
            return;
        }

        execute_plugin("ai.photocraft.plugins.face_parts", "mask", #{
            parsing_classes: classes
        });
    }
}
