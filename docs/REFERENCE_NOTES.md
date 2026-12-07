# Изученные референсы и принятые решения

Проверены исходники перечисленных ниже официальных репозиториев. Реализация
самостоятельная; предыдущие экспериментальные notebooks не используются.

| Референс | Изученные файлы | Что используется |
|---|---|---|
| [U-ViT](https://github.com/baofff/U-ViT) | `configs/imagenet64_uvit_mid.py`, `libs/uvit.py`, `libs/timm.py`, `sde.py`, `eval.py`, `datasets.py`, `dpm_solver_pytorch.py`, `README.md` | Оригинальный класс UViT, конфигурация M/4, preprocessing, ScoreModel, ReverseSDE, EM и DPM-Solver |
| [CNNDetection](https://github.com/PeterWang512/CNNDetection) | `train.py`, `networks/trainer.py`, `networks/base_model.py`, `validate.py`, `data/__init__.py`, `data/datasets.py` | Один logit, BCEWithLogitsLoss, отдельная validation, model + optimizer в checkpoint |
| [GenImage](https://github.com/GenImage-Dataset/GenImage/blob/main/Readme.md) | `Readme.md` | Разделение train/val и real/fake на 1000 семантических классах |
| [DG](https://github.com/alsdudrla10/DG) | `README.md`, `train.py` | Последовательность pretrained generator → собственные fake samples → отдельное обучение discriminator |
| [DG_imagenet](https://github.com/alsdudrla10/DG_imagenet) | `README.md`, `train.py`, `data_tool.py` | Отдельные кеши реальных и сгенерированных данных, ImageNet WNID folders |

## Существенные отличия и ограничения

- U-ViT закреплён на commit `ce551708dc9cde9818d2af7d84dfadfeb7bd9034`.
  На старте проверяются HEAD, исходные bytes используемых файлов и SHA-256 весов.
- [Официальный M/4 checkpoint](https://drive.google.com/file/d/1igVgRY7-A0ZV3XqdNcMGOnIGOxKr9azv/view)
  указан в README U-ViT. Пользователь подключает этот файл к Kaggle; скрытой
  подстановки случайных весов, другой модели или другого checkpoint нет.
- Вызывается оригинальная `sde.euler_maruyama`: grid `append(0, linspace(.001,1,50))`,
  отрицательный dt, diffusion noise на всех шагах кроме последнего; ScoreModel
  использует время `t * 999`. DPM-Solver вызывается как в `eval.py`: linear VP,
  `time_input_type='0'`, `eps=1e-4`, `fast_version=True`, 50 steps.
- Единственная адаптация EM — отдельный CPU RNG stream на sample вместо глобального
  `torch.randn_like`. Function globals предоставляют узкий proxy, исходный файл
  не меняется. На CPU результат совпадает побитово с оригинальным sampler для
  одного sample при одинаковом потоке noise. GPU arithmetic может давать небольшие
  отличия при смене batch size/устройства/версии библиотек. ID, seed и сами noise
  tensors от них не зависят. Cache сохраняет фактически полученные uint8 изображения.
- Checkpoint загружается как официальный raw state_dict с `strict=True`.
  U-ViT заморожена, все sampling calls выполняются в `torch.inference_mode()`.
  Sampler states/coefficients остаются float32; опциональный FP16 autocast применяется
  только к model forward с возвратом predictions в float32. Без classifier-free guidance
  и без дообучения. Precision сохранена в cache provenance.
  Gradient checkpointing отключён только при inference; параметры и архитектура
  остаются исходными, training configuration сохраняется без изменения.
- В ImageNet loader U-ViT class ID задаётся сортировкой WNID из filename prefix.
  Здесь эта сортировка дополнительно сверяется со стандартным
  [ImageNet class index](https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json).
  Индексы остаются исходными 0–999; это не нумерация строк ILSVRC devkit 1–1000.
- У оригинального U-ViT есть random flip при обучении и sampling labels
  пропорционально частотам классов. Здесь детерминированный center crop без flip
  и равномерные class conditions, согласно постановке эксперимента.
- CNNDetection использует pretrained ResNet и другую конвенцию бинарных labels.
  Здесь новая небольшая CNN с нуля, **real=1, fake=0**, GroupNorm и SiLU.
  Его ImageNet mean/std normalization и JPEG/blur augmentation не перенесены.
- Из GenImage не загружаются изображения: все fake принадлежат именно выбранному
  checkpoint U-ViT и указанному sampler. Real split берётся из официального ImageNet.
- Архитектуры DG, time conditioning, noise perturbation, pretrained classifiers,
  guidance и latent diffusion в эту реализацию не перенесены.

## Смысл logit

При равных priors оптимальный binary discriminator удовлетворяет
`D*(x)=p_data(x)/(p_data(x)+p_theta0(x))`, а его logit равен
`log p_data(x) - log p_theta0(x)`. Здесь `p_theta0` — распределение frozen U-ViT
при **конкретном EM50 (или проверенном EM100) sampler и precision**, uniform conditioning, clipping и uint8 quantization.
Конечная CNN на конечном dataset лишь приближает это отношение. Высокая accuracy
не доказывает точность density ratio. Поэтому сохраняются raw logits, saturation,
generalization gap и held-out per-class metrics.

## Original Kaggle input / portable real bundle

The [official competition data description](https://www.kaggle.com/competitions/imagenet-object-localization-challenge/data)
specifies flat validation images and LOC_val_solution.csv containing ImageId and
PredictionString (WNID plus box coordinates, possibly multiple same-class boxes).
The reader uses WNIDs only for class labels; localization boxes do not affect crop.
The bundled [standard ImageNet class index](https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json)
contains the reference 1000 WNIDs/names. Its zero-based sorted order is checked against
U-ViT's convention; competition one-based class numbers are not used.

[gdown](https://github.com/wkentaro/gdown/tree/v5.2.0) is used only to fetch the official
public checkpoint ID when no suitable local/Input file exists. Upstream files are
never patched. Integrity/shape/finite checks and observed SHA are distinct from a
trusted external release checksum, which remains optional and user-supplied.
