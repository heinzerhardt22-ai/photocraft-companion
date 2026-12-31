# AI Face Parts Mask (BiSeNet ResNet18)

[![Plugin: AI Face Parts Mask](https://img.shields.io/badge/Plugin-AI_Face_Parts_Mask-blue.svg)](plugin.json)
[![Model: yakhyo face-parsing ResNet18](https://img.shields.io/badge/Model-face--parsing_ResNet18-purple.svg)](https://github.com/yakhyo/face-parsing)
[![Type: Native AI](https://img.shields.io/badge/Type-Native_AI_(ONNX)-green.svg)](plugin.json)

**English:**
Local face-parsing plugin for PhotoCraft powered by a BiSeNet ResNet18 model (19 classes) running via ONNX Runtime on the CPU.
It finds facial parts such as eyebrows, eyes, nose, mouth and hair and builds a selection mask from the chosen classes. By default the mask covers the eyebrows and eyes.

### Sub-Actions & Operating Modes:
- **Create Layer Mask:** Loads the neural face-part mask into a selection and applies it as a non-destructive layer mask on the source layer.

### Use Cases:
- **Portrait Retouching:** Select eyes and eyebrows quickly to brighten or sharpen only those areas.
- **Local Adjustments:** Limit curves, sharpening or colour changes to skin, hair or lips by changing the selected classes.
- **Non-Destructive Work:** The mask can be refined later with brushes in PhotoCraft.

### Model Weights:
- **Direct Download:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 MB, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Repository:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)

---

**Русский:**
Плагин локального парсинга частей лица для PhotoCraft на базе модели BiSeNet ResNet18 (19 классов), работающей через ONNX Runtime на CPU.
Находит части лица, такие как брови, глаза, нос, рот и волосы, и строит маску выделения по выбранным классам. По умолчанию маска включает брови и глаза.

### Поддействия и режимы работы:
- **Создать маску слоя:** Переносит нейросетевую маску частей лица в выделение и накладывает её как неразрушающую маску слоя.

### Практическое применение:
- **Ретушь портретов:** Быстро выделить глаза и брови, чтобы осветлить или повысить резкость только этих областей.
- **Локальная коррекция:** Ограничить кривые, резкость или цвет коже, волосам или губам, изменив выбранные классы.
- **Неразрушающая работа:** Маску можно позже уточнить мягкой кистью в PhotoCraft.

### Ссылки на веса модели:
- **Прямое скачивание:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 МБ, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Репозиторий:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)
