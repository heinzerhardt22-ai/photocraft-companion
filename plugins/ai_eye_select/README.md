# AI Eye Select (SAM 2.1, Click)

[![Plugin: AI Eye Select](https://img.shields.io/badge/Plugin-AI_Eye_Select-blue.svg)](plugin.json)
[![Model: SAM 2.1 tiny](https://img.shields.io/badge/Model-SAM_2.1_tiny-purple.svg)](https://github.com/facebookresearch/sam2)
[![Type: Native AI](https://img.shields.io/badge/Type-Native_AI_(ONNX)-green.svg)](plugin.json)

**English:**
Click-based eye selection for PhotoCraft using Meta's Segment Anything 2.1 (tiny) model, running on the CPU through ONNX Runtime.
You place the points yourself in a small window: a left click selects, a right click or Shift+click excludes. The plugin then creates a layer mask for the iris, the pupil or the white of the eye.

### Sub-Actions & Operating Modes:
- **Ebenenmaske: Iris:** Positive points on the coloured ring. One or two points are usually enough.
- **Ebenenmaske: Pupille:** First a point in the pupil, then one in the iris. The pupil is fitted as a circle inside the iris.
- **Ebenenmaske: Weißes:** Several points on the white of the eye. A right click on the iris excludes it.

### Use Cases:
- **Eye Retouching:** Brighten the iris or whiten the sclera without touching the skin.
- **Precise Local Adjustments:** Limit curves or colour changes to the iris only.
- **Non-Destructive Work:** Masks can be refined later with brushes in PhotoCraft.

### Tips:
- Run the plugin on a clean copy of the photo. Earlier steps such as Generative Fill or background removal change the image.
- Zoom the photo in PhotoCraft beforehand if the eye is small. The window shows the image scaled to fit.
- The pupil needs the eyelid to be open. A lid that covers the top of the pupil is handled by the circle fit.

### Model Weights:
- **Encoder:** [sam2_hiera_tiny_encoder.onnx](https://github.com/heinzerhardt22-ai/photocraft-companion/releases/download/models-sam2-tiny-1/sam2_hiera_tiny_encoder.onnx) (128 MB, SHA-256 `4cc015ee18520e93f8c7ddfeaca7436039daaaaf19721b4b96a8810a805e82f7`)
- **Decoder:** [sam2_hiera_tiny_decoder.onnx](https://github.com/heinzerhardt22-ai/photocraft-companion/releases/download/models-sam2-tiny-1/sam2_hiera_tiny_decoder.onnx) (20 MB, SHA-256 `f5a4bd656c143899fb7f52d64ed81e6f6aeb37d477a0b6da50146ac7cf2187bf`)
- **Source:** [facebookresearch/sam2](https://github.com/facebookresearch/sam2), Apache-2.0

---

**Русский:**
Выбор глаза по точкам для PhotoCraft на основе модели Segment Anything 2.1 (tiny) от Meta, работающей на CPU через ONNX Runtime.
Точки вы ставите сами в небольшом окне: левый клик выбирает, правый клик или Shift+клик исключает. Плагин создаёт маску слоя для радужки, зрачка или белка глаза.

### Поддействия и режимы работы:
- **Маска слоя: Iris (Радужка):** Положительные точки на цветном кольце. Обычно хватает одной-двух.
- **Маска слоя: Pupille (Зрачок):** Сначала точка в зрачке, затем одна в радужке. Зрачок подгоняется как круг внутри радужки.
- **Маска слоя: Weißes (Белок):** Несколько точек на белке глаза. Правый клик на радужке её исключает.

### Практическое применение:
- **Ретушь глаз:** Осветлить радужку или белок, не затрагивая кожу.
- **Точная локальная коррекция:** Ограничить кривые или цвет только радужкой.
- **Неразрушающая работа:** Маски можно позже уточнить кистью в PhotoCraft.

### Советы:
- Запускайте плагин на чистой копии фото. Предыдущие шаги, например генеративная заливка или удаление фона, меняют изображение.
- Если глаз маленький, приблизьте фото в PhotoCraft заранее. Окно показывает изображение, уменьшенное под размер.
- Зрачок нужно видеть, веко может закрывать его верх, это учитывает подгонка круга.

### Веса модели:
- **Энкодер:** [sam2_hiera_tiny_encoder.onnx](https://github.com/heinzerhardt22-ai/photocraft-companion/releases/download/models-sam2-tiny-1/sam2_hiera_tiny_encoder.onnx) (128 МБ, SHA-256 `4cc015ee18520e93f8c7ddfeaca7436039daaaaf19721b4b96a8810a805e82f7`)
- **Декодер:** [sam2_hiera_tiny_decoder.onnx](https://github.com/heinzerhardt22-ai/photocraft-companion/releases/download/models-sam2-tiny-1/sam2_hiera_tiny_decoder.onnx) (20 МБ, SHA-256 `f5a4bd656c143899fb7f52d64ed81e6f6aeb37d477a0b6da50146ac7cf2187bf`)
- **Источник:** [facebookresearch/sam2](https://github.com/facebookresearch/sam2), Apache-2.0
