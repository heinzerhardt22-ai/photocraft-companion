# AI Face Parts Mask (BiSeNet ResNet18)

[![Plugin: AI Face Parts Mask](https://img.shields.io/badge/Plugin-AI_Face_Parts_Mask-blue.svg)](plugin.json)
[![Model: yakhyo face-parsing ResNet18](https://img.shields.io/badge/Model-face--parsing_ResNet18-purple.svg)](https://github.com/yakhyo/face-parsing)
[![Type: Native AI](https://img.shields.io/badge/Type-Native_AI_(ONNX)-green.svg)](plugin.json)

**English:**
Local face-parsing plugin for PhotoCraft powered by a BiSeNet ResNet18 model (19 classes) running via ONNX Runtime on the CPU.
Each face part has its own entry in the sub-action menu: eyebrows, pupils, eyeball (white of the eye), mouth, lips, hair, the whole person and background. Choosing an entry creates a layer mask for exactly that part.

### Sub-Actions & Operating Modes:
- **Ebenenmaske: Augenbrauen / Pupillen / Augapfel / Mund / Lippen / Haare / Ganze Person / Hintergrund:** Loads the neural mask for that part into a selection and applies it as a non-destructive layer mask on the source layer.

### Use Cases:
- **Portrait Retouching:** Mask the eyes and eyebrows to brighten or sharpen only those areas.
- **Local Adjustments:** Limit curves, sharpening or colour changes to the whole person, hair or lips.
- **Non-Destructive Work:** Masks can be refined later with brushes in PhotoCraft.

### Tips:
- Pupils are found as the darkest blob inside each eye region, the eyeball is the rest of the eye. On dark or strongly shadowed eyes the pupil can be missed, so check the mask.
- Run the plugin on a clean copy of the photo. Earlier steps such as Generative Fill or background removal change the image the model sees.
- The model works at 512 × 512 pixels. Small parts such as eyes can look soft, so refine them with a brush on the layer mask if needed.

### Model Weights:
- **Direct Download:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 MB, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Repository:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)

---

**Русский:**
Плагин локального парсинга частей лица для PhotoCraft на базе модели BiSeNet ResNet18 (19 классов), работающей через ONNX Runtime на CPU.
Для каждой части лица есть отдельный пункт в меню поддействий: брови, глаза, рот, губы, волосы, весь человек и фон. Выбор пункта создаёт маску слоя только для этой части.

### Поддействия и режимы работы:
- **Маска слоя: Брови / Зрачки / Белок глаза / Рот / Губы / Волосы / Весь человек / Фон:** Переносит нейросетевую маску выбранной части в выделение и накладывает её как неразрушающую маску слоя.

### Практическое применение:
- **Ретушь портретов:** Замаскировать глаза и брови, чтобы осветлить или повысить резкость только этих областей.
- **Локальная коррекция:** Ограничить кривые, резкость или цвет всему человеку, волосам или губам.
- **Неразрушающая работа:** Маски можно позже уточнить мягкой кистью в PhotoCraft.

### Советы:
- Зрачок находится как самое тёмное пятно внутри каждого глаза, белок глаза — остальная часть глаза. На тёмных или сильно затенённых глазах зрачок может не найтись, проверяйте маску.
- Запускайте плагин на чистой копии фото. Предыдущие шаги, такие как генеративное заполнение или удаление фона, меняют изображение, которое видит модель.
- Модель работает с разрешением 512 × 512 пикселей. Мелкие детали, например глаза, могут выглядеть мягко, их можно доработать кистью на маске слоя.

### Ссылки на веса модели:
- **Прямое скачивание:** [resnet18_v2.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx) (53 МБ, SHA-256 `e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16`)
- **Репозиторий:** [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing)
