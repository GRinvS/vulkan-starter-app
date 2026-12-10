# Лабораторная работа №3 — Текстурирование (вариант 1)

Базовое задание на оценку 3. Основано на исправленной лабораторной №2.

## Сборка (Windows, Visual Studio 2019)

Нужны VS 2019 16.11 с C++ (MSVC v142), Windows SDK, CMake 3.20+, Git и установленный Vulkan SDK с `glslc` в PATH. Сохранены исходные версии GLFW, vk-bootstrap, VMA, ImGUI и GLM. CMake дополнительно загружает stb_image из GitHub; при первой сборке нужен интернет.

```bat
cmake --preset msvc-debug
cmake --build build-debug --config Debug --parallel
```

Откройте `build-debug/vulkan-starter-app.sln`, назначьте `vulkan-starter-app` запускаемым проектом (Set as Startup Project) и запустите Ctrl+F5. Рабочая директория — корень проекта, где находятся `shaders` и `textures` (установлена CMake). Можно также запустить из корня проекта:

```bat
build-debug\Debug\vulkan-starter-app.exe
```

Не копируйте старый CMakeLists.txt: в новом добавлена зависимость stb_image. Не переносите старые SPIR-V и build-debug.

## Реализация

- Куб: 24 вершины, 36 индексов; нормали и UV вычисляются по граням. Каждая грань получает одну и ту же текстуру.
- `textures/brick.png`: оригинальное изображение, включено в репозиторий. Декодируется через `stbi_load` в RGBA8. В рантайме изображение не генерируется.
- `uploadBuffer`: временный staging buffer с CPU-доступом; GPU-буфер с DEVICE_LOCAL и TRANSFER_DST. `vkCmdCopyBuffer` и барьер до чтения вершин/индексов.
- `createTexture`: staging buffer, DEVICE_LOCAL VkImage (sRGB), `vkCmdCopyBufferToImage`, переходы UNDEFINED → TRANSFER_DST_OPTIMAL → SHADER_READ_ONLY_OPTIMAL, VkImageView и VkSampler.
- Один descriptor set: binding 0 — UNIFORM_BUFFER_DYNAMIC, binding 1 — COMBINED_IMAGE_SAMPLER. Динамический шаг выровнен по minUniformBufferOffsetAlignment. В буфере два слота, каждый хранит матрицы и параметры освещения. При привязке передаётся динамическое смещение `model_stride * model_index`.
- По умолчанию один куб (вариант 1). В разделе Object есть необязательная галочка Show second cube (UBO demo), чтобы проверить вторую структуру в том же буфере и тот же descriptor set без добавления другой текстуры.
- Фрагментный шейдер использует texel как альбедо в модели Блинна–Фонга. Нет push constants, дополнительных текстур, анимации или дополнительных эффектов.
- Camera: позиция, углы поворота, FOV. Material: цвет блика, shininess. Directional Light и Ambient Light: параметры освещения. Object: трансформации.

## Проверка после сборки

1. Видна кирпичная текстура на кубе; поверните объект, чтобы увидеть другие грани.
2. Измените FOV, позицию и поворот камеры; сбросьте Reset camera.
3. Измените направление, цвет и интенсивность света и ambient; измените цвет и степень блика.
4. Включите второй куб: оба используют одну текстуру, но имеют разные матрицы модели через dynamic offset.
5. Откройте код uploadBuffer и createTexture для проверки DEVICE_LOCAL и staging copy.

Исходный код проверен статически; сборка и запуск на Windows с Vulkan SDK не проверены в среде подготовки.
