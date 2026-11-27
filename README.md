<p align="center">
  <img src="docs/atril.svg" width="420" alt="Atril">
</p>

# Atril

Atril es un reproductor y generador de música para el navegador. Puedes escuchar una obra de la biblioteca, aislar su pista de piano, pedirle al modelo que la continúe o crear una pieza desde cero. Un archivo MIDI funciona como una partitura digital: indica qué notas tocar, cuándo y con qué instrumento.

La partitura, la aguja del tocadiscos y el piano animado siguen el audio. Las piezas generadas se pueden guardar como archivos MIDI con el nombre que elijas.

![Atril reproduciendo una sonata de Beethoven. Se ven el cuaderno de partituras, el tocadiscos y las manos sobre el piano virtual.](docs/atril-en-uso.jpg)

[![Versión publicada](https://img.shields.io/github/v/release/JamesKristofUbiarco/proyecto-midi?style=flat-square&label=Versi%C3%B3n)](https://github.com/JamesKristofUbiarco/proyecto-midi/releases)
[![Licencia MIT](https://img.shields.io/github/license/JamesKristofUbiarco/proyecto-midi?style=flat-square&label=Licencia)](LICENSE)
[![Estrellas en GitHub](https://img.shields.io/github/stars/JamesKristofUbiarco/proyecto-midi?style=flat-square&label=Estrellas&logo=github)](https://github.com/JamesKristofUbiarco/proyecto-midi/stargazers)
[![Último commit](https://img.shields.io/github/last-commit/JamesKristofUbiarco/proyecto-midi/main?style=flat-square&label=%C3%9Altimo%20commit)](https://github.com/JamesKristofUbiarco/proyecto-midi/commits/main/)
[![Commits del último mes](https://img.shields.io/github/commit-activity/m/JamesKristofUbiarco/proyecto-midi/main?style=flat-square&label=Commits%2Fmes)](https://github.com/JamesKristofUbiarco/proyecto-midi/activity)
[![Colaboradores](https://img.shields.io/github/contributors/JamesKristofUbiarco/proyecto-midi?style=flat-square&label=Colaboradores)](https://github.com/JamesKristofUbiarco/proyecto-midi/graphs/contributors)
[![Descargar ZIP](https://img.shields.io/badge/Descargar-ZIP-795034?style=flat-square)](https://github.com/JamesKristofUbiarco/proyecto-midi/archive/refs/heads/main.zip)

## Inicio rápido

### 1. Instala Git y uv

Git descarga el proyecto y su colección de música. uv prepara Python y las bibliotecas que necesita Atril. Puedes instalar Git desde su [página de descargas](https://git-scm.com/downloads/).

**Linux y macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows con PowerShell**

```powershell
winget install --id=astral-sh.uv -e
```

Abre una terminal nueva y ejecuta `uv --version` para comprobar la instalación. La [guía oficial de uv](https://docs.astral.sh/uv/getting-started/installation/) muestra otros métodos.

### 2. Descarga y abre Atril

```bash
git clone https://github.com/JamesKristofUbiarco/proyecto-midi.git
cd proyecto-midi
uv run main.py
```

La primera vez, uv prepara el entorno con Python 3.14 y Atril descarga los archivos MIDI. Dale unos minutos. Cuando esté listo, abrirá el navegador en [http://127.0.0.1:8765](http://127.0.0.1:8765). La versión del modelo entrenada para este proyecto ya viene incluida. Para cerrar Atril, pulsa `Ctrl+C` en la terminal.

Atril usa FluidSynth para que un clavecín, un violín y un piano tengan sonidos distintos. Si la biblioteca no está instalada en tu equipo, la app usa un sonido básico y desactiva el selector de timbres.

## Primeros pasos en la interfaz

1. **Escucha una obra.** En **Fuente**, elige **MIDI original** para oír todos los instrumentos del archivo o **Pista de piano** para escuchar la pista elegida por el proyecto. Selecciona **Artista** y **Obra**, pulsa **Preparar fragmento** y luego **Reproducir**. En **Desde (s)** puedes cambiar dónde empieza el fragmento.
2. **Continúa una melodía.** En **Continuación generada**, elige una obra y prepara el fragmento. El modelo toma unas notas del comienzo de su pista de piano y propone cómo seguir.
3. **Crea una pieza.** En **Generar desde cero**, ajusta la extensión, la variedad melódica, el timbre y el pulso. Pulsa **Generar pieza**. Con los mismos ajustes puedes obtener otra pieza al volver a pulsar el botón.
4. **Guarda tu música.** En los dos modos de generación, escribe un nombre y pulsa **Guardar MIDI**. El archivo conserva los ajustes del fragmento preparado. Las continuaciones proponen un nombre terminado en `-extension`.

## Primeros pasos en el código

| Archivo | Qué puedes revisar |
| --- | --- |
| [Cuaderno del proyecto](output/jupyter-notebook/Procesamiento_MIDI.ipynb) | Cómo se preparan las obras, se entrena el modelo y se comparan los resultados. |
| [main.py](main.py) | Cómo se carga el modelo y cómo se convierten sus notas en audio. |
| [atril.html](atril.html) | Los controles de la página, la partitura y las animaciones. |
| [modelo_midi.pt](output/jupyter-notebook/modelo_midi.pt) | Lo que aprendió el modelo al entrenar. |

El modelo es una **LSTM**, un tipo de red que usa lo que acaba de leer para predecir qué viene después. Atril le da pequeñas instrucciones musicales, llamadas *tokens*, que representan cosas como una altura, una duración o el comienzo de un compás.

### Ajusta y reentrena el modelo

1. Ejecuta `uv run jupyter-lab` en la carpeta del proyecto y abre el [cuaderno](output/jupyter-notebook/Procesamiento_MIDI.ipynb).
2. En **Parte 8. Hiperparámetros**, puedes ajustar `experimentos` para probar distintos tamaños de memoria, `epocas` para cambiar cuántas veces se repasan los ejemplos o `lote` para decidir cuántos ejemplos se procesan juntos. Conviene cambiar un ajuste a la vez para saber cuál tuvo efecto.
3. Haz una copia de `modelo_midi.pt` si quieres conservar el modelo actual. Cambia `entrenar` a `True` y ejecuta el cuaderno desde el inicio. Puede tardar varios minutos. La sección **Métricas** compara los resultados con obras de validación y usa un grupo de prueba para evaluar el modelo elegido.
4. El cuaderno guarda el modelo junto al cuaderno en `modelo_midi.pt`. Cierra y vuelve a abrir Atril con `uv run main.py` para cargarlo.

### Carga otros pesos o cambia cómo se genera una pieza

Para probar otro archivo de pesos compatible, cambia `ruta_modelo` en [main.py](main.py) y reinicia Atril. El archivo debe usar la misma lista de instrucciones musicales y el mismo tamaño de representación de notas, llamado `embedding`. Si cambias ese tamaño al entrenar, actualiza también el valor que recibe `ModeloMIDI` en `main.py`.

Para experimentar con el generador en la web, busca `generar_midi` en [main.py](main.py). `cantidad` limita cuántas instrucciones puede añadir y `temperatura` controla cuánto se aparta de las opciones más probables.

## Licencia

El código de Atril se distribuye bajo la [licencia MIT](LICENSE). La colección MIDI tiene sus propios términos, disponibles en la [ficha de la colección](https://huggingface.co/datasets/ygonet/midi-classical-music).
