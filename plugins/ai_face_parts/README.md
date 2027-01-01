# AI Face Parts Mask (BiSeNet ResNet18)

[![Plugin: AI Face Parts Mask](https://img.shields.io/badge/Plugin-AI_Face_Parts_Mask-blue.svg)](plugin.json)
[![Model: yakhyo face-parsing ResNet18](https://img.shields.io/badge/Model-face--parsing_ResNet18-purple.svg)](https://github.com/yakhyo/face-parsing)
[![Type: Interactive UI](https://img.shields.io/badge/Type-Interactive_UI_(ONNX)-green.svg)](plugin.json)

**English:**
Local face-parsing plugin for PhotoCraft powered by a BiSeNet ResNet18 model (19 classes) running via ONNX Runtime on the CPU.
A panel lets you choose which face parts to select: eyebrows, eyes, nose, mouth, lips, hair, skin or background. The plugin then builds a layer mask from exactly those parts.

### Panel & Operating Modes:
- **Panel:** Toggle each face part on or off, then press **Create Layer Mask**. By default eyebrows and eyes are on.
- **Create Layer Mask (sub-action):** Loads the neural mask into a selection and applies it as a non-destructive layer mask on the source layer.

### Use Cases:
- **Portrait Retouching:** Select eyes and eyebrows to brighten or sharpen only those areas.
- **Local Adjustments:** Limit curves, sharpening or colour changes to skin, hair or lips.
- **Non-Destructive Work:** The mask can be refined later with brushes in PhotoCraft.

### Tips:
- Run the plugin on a clean copy of the photo. Earlier steps such as Generative Fill or background removal change the image the model sees.
- The model works at 512 × 512 pixels. Small parts such as eyes can look soft, so refine them with a brush on the layer mask if needed.

### Model Weights:
- **Direct Download:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 MB, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Repository:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)

---

**Русский:**
Плагин локального парсинга частей лица для PhotoCraft на базе модели BiSeNet ResNet18 (19 классов), работающей через ONNX Runtime на CPU.
Панель позволяет выбрать части лица для выделения: брови, глаза, нос, рот, губы, волосы, кожу или фон. Плагин строит маску слоя только по выбранным частям.

### Панель и режимы работы:
- **Панель:** Включите нужные части лица и нажмите **Создать маску**. По умолчанию включены брови и глаза.
- **Создать маску слоя (поддействие):** Переносит нейросетевую маску в выделение и накладывает её как неразрушающую маску слоя.

### Практическое применение:
- **Ретушь портретов:** Выделить глаза и брови, чтобы осветлить или повысить резкость только этих областей.
- **Локальная коррекция:** Ограничить кривые, резкость или цвет коже, волосам или губам.
- **Неразрушающая работа:** Маску можно позже уточнить мягкой кистью в PhotoCraft.

### Советы:
- Запускайте плагин на чистой копии фото. Предыдущие шаги, такие как генеративное заполнение или удаление фона, меняют изображение, которое видит модель.
- Модель работает с разрешением 512 × 512 пикселей. Мелкие детали, например глаза, могут выглядеть мягко, их можно доработать кистью на маске слоя.

### Ссылки на веса модели:
- **Прямое скачивание:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 МБ, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Репозиторий:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)
