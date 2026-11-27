import argparse
from base64 import b64encode
import io
import json
import subprocess
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Timer
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pretty_midi
import torch
from huggingface_hub.constants import HF_HOME
from IPython.display import Audio
from miditok import REMI, TokSequence, TokenizerConfig
from pretty_midi.fluidsynth import _HAS_FLUIDSYNTH as hay_fluidsynth
from symusic import Score
from torch import nn

RAIZ = Path(__file__).resolve().parent
REVISION = "3e1b00dc31a566daeb7cc8cbb28dabc4c5e88f54"
REPOSITORIO = "https://huggingface.co/datasets/ygonet/midi-classical-music"
CARPETA_MIDI = Path(HF_HOME) / "midi-clasico" / REVISION
nota_minima, nota_maxima = 21, 108
pasos, semilla = 256, 42
dispositivo = torch.device("cpu")

TIMBRES = {
    -1: "De la fuente", 0: "Piano de cola", 6: "Clavecín", 8: "Celesta",
    12: "Marimba", 19: "Órgano", 24: "Guitarra clásica", 40: "Violín",
    42: "Violonchelo", 46: "Arpa", 48: "Cuerdas", 71: "Clarinete", 73: "Flauta",
}
PISTA_PIANO = "Pista de piano"
MIDI_ORIGINAL = "MIDI original"
DESDE_CERO = "Generar desde cero"
CONTINUACION = "Continuación generada"
FUENTES = (PISTA_PIANO, MIDI_ORIGINAL, CONTINUACION, DESDE_CERO)

config_remi = TokenizerConfig(
    pitch_range=(nota_minima, nota_maxima + 1),
    beat_res={(0, 4): 8, (4, 12): 4},
    num_velocities=32,
    special_tokens=["PAD", "BOS", "EOS"],
    use_tempos=True,
    use_time_signatures=True,
    use_programs=False,
    remove_duplicated_notes=True
)
tokenizador = REMI(config_remi)
vocabulario = len(tokenizador)
id_inicio = tokenizador["BOS_None"]
id_fin = tokenizador["EOS_None"]
tipos_token = [tokenizador[i].split("_", 1)[0] for i in range(vocabulario)]


class ModeloMIDI(nn.Module):
    def __init__(self, vocabulario, embedding, unidades, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocabulario, embedding)
        self.lstm = nn.LSTM(embedding, unidades, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.salida = nn.Linear(unidades, vocabulario)

    def forward(self, ids):
        estados, _ = self.lstm(self.embedding(ids))
        return self.salida(self.dropout(estados))

def elegir_pista(score, solo_piano=True):
    candidatas = []
    for indice, pista in enumerate(score.tracks):
        if pista.is_drum or not pista.notes or (solo_piano and pista.program != 0):
            continue
        alturas = pista.notes.numpy()["pitch"]
        notas = int(((alturas >= nota_minima) & (alturas <= nota_maxima)).sum())
        if notas:
            candidatas.append((notas, indice))
    return max(candidatas, key=lambda pista: pista[0])[1] if candidatas else None


def cargar_biblioteca():
    rutas = sorted((CARPETA_MIDI / "data").glob("*.mid"))
    if len(rutas) != 4796:
        print("Descargando la colección MIDI…", flush=True)
        CARPETA_MIDI.mkdir(parents=True, exist_ok=True)
        git = ["git", "-C", str(CARPETA_MIDI)]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth", "1", REPOSITORIO, REVISION], check=True)
        subprocess.run([*git, "checkout", "-q", "FETCH_HEAD", "--", "data"], check=True)
        rutas = sorted((CARPETA_MIDI / "data").glob("*.mid"))

    biblioteca = {}
    for ruta in rutas:
        try:
            obra = Score(ruta)
        except (OSError, RuntimeError, ValueError):
            continue
        indice = elegir_pista(obra)
        if indice is not None:
            biblioteca[ruta.stem] = (ruta, indice)
    if not biblioteca:
        raise RuntimeError("La colección no tiene obras de piano disponibles.")
    return biblioteca


@torch.inference_mode()
def preparar_semilla(piano):
    secuencia, = tokenizador(piano)
    ids = [id_inicio, *secuencia.ids]
    duraciones_semilla = [i for i, token in enumerate(ids[:48]) if tipos_token[token] == "Duration"]
    if duraciones_semilla:
        ultimo = duraciones_semilla[-1]
    else:
        ultimo = next((i for i, token in enumerate(ids) if tipos_token[token] == "Duration"), -1)
    if ultimo == -1:
        raise ValueError("La pista no tiene una nota REMI completa.")
    return ids[:ultimo + 1]


@torch.inference_mode()
def generar_midi(ids, semilla_muestreo=None, cantidad=224, temperatura=0.85):
    generador = torch.Generator(device=dispositivo)
    if semilla_muestreo is None:
        generador.seed()
    else:
        generador.manual_seed(semilla_muestreo)
    mejor_modelo.eval()

    desde_cero = len(ids) == 1
    posicion = -1
    ultima_altura = None
    notas_en_posicion = 0
    ultimo_final_completo = 0
    for paso in range(cantidad):
        entrada = torch.tensor([ids[-pasos:]], device=dispositivo)
        puntajes = mejor_modelo(entrada)[0, -1]
        permitidos = tokenizador.tokens_types_graph[tipos_token[ids[-1]]]
        if len(ids) == 1:
            permitidos = {"Bar"}
        elif desde_cero:
            # Limita los huecos entre ataques y conserva el compás de 4/4.
            anterior = tipos_token[ids[-1]]
            if anterior == "Bar":
                permitidos = {"TimeSig"} if len(ids) == 2 else {"Position"}
            elif anterior == "TimeSig":
                permitidos = {"Position"}
            elif anterior == "Tempo":
                permitidos = {"Pitch"}
            else:
                permitidos = permitidos - {"TimeSig", "PitchDrum"}
                if ultima_altura is not None:
                    permitidos -= {"Tempo"}
                if posicion < 23:
                    permitidos -= {"Bar"}
                if notas_en_posicion >= 3:
                    permitidos -= {"Pitch"}

        candidatos = []
        penalizaciones = []
        for i, tipo in enumerate(tipos_token):
            if tipo not in permitidos or tipo in {"BOS", "PAD"} or (tipo == "EOS" and paso < 80):
                continue
            penalizacion = 0
            if desde_cero:
                valor = tokenizador[i].split("_", 1)[1]
                if tipo == "TimeSig" and valor != "4/4":
                    continue
                if tipo == "Tempo" and not 72 <= float(valor) <= 115:
                    continue
                if tipo == "Position":
                    limite = 2 if posicion < 0 else min(31, posicion + 8)
                    if not posicion < int(valor) <= limite:
                        continue
                if tipo == "Pitch" and ultima_altura is not None:
                    salto = abs(int(valor) - ultima_altura)
                    penalizacion = .10 * max(0, salto - 5)
            candidatos.append(i)
            penalizaciones.append(penalizacion)

        if not candidatos:
            break

        puntajes_filtrados = puntajes[candidatos]
        if desde_cero:
            puntajes_filtrados = puntajes_filtrados - puntajes.new_tensor(penalizaciones)
        mejores, posiciones = torch.topk(puntajes_filtrados, min(8, len(candidatos)))
        muestra = torch.multinomial((mejores / temperatura).softmax(dim=0), 1, generator=generador).item()
        siguiente = candidatos[posiciones[muestra].item()]
        if siguiente == id_fin:
            break
        ids.append(siguiente)
        if desde_cero:
            tipo = tipos_token[siguiente]
            valor = tokenizador[siguiente].split("_", 1)[1]
            if tipo in {"Bar", "Position"}:
                posicion = -1 if tipo == "Bar" else int(valor)
                notas_en_posicion = 0
            elif tipo == "Pitch":
                ultima_altura = int(valor)
            elif tipo == "Duration":
                notas_en_posicion += 1
                ultimo_final_completo = len(ids)

    fin = ultimo_final_completo if desde_cero else len(ids)
    score = tokenizador.decode([TokSequence(ids=ids[1:fin])])
    if desde_cero:
        score.sort()
    return score

def preparar_fragmento(obra, fuente, instrumento, tono, velocidad, inicio, cantidad=224, temperatura=0.85,
                       midi_externo=None):
    if midi_externo is not None:
        nombre, contenido = midi_externo
        try:
            score = Score.from_midi(contenido)
        except (RuntimeError, ValueError) as error:
            raise ValueError("No pude abrir el archivo. Elige un MIDI válido.") from error
        titulo = Path(nombre).stem
        if fuente == PISTA_PIANO:
            indice = elegir_pista(score)
            if indice is None:
                indice = elegir_pista(score, solo_piano=False)
            if indice is None:
                raise ValueError("Este MIDI no tiene una pista melódica en el rango del piano.")
            pista = score.tracks[indice]
            pista.notes.filter(lambda nota: nota_minima <= nota.pitch <= nota_maxima)
            pista.program = 0
            score.tracks = [pista]
    elif fuente == DESDE_CERO:
        score = generar_midi([id_inicio], cantidad=cantidad, temperatura=temperatura)
        inicio = 0
        titulo = "Pieza generada"
    else:
        ruta, indice = biblioteca[obra]
        score = Score(ruta)
        titulo = obra.split("-", 1)[-1].replace("_", " ").capitalize()
        if fuente != MIDI_ORIGINAL:
            pista = score.tracks[indice]
            pista.notes.filter(lambda nota: nota_minima <= nota.pitch <= nota_maxima)
            score.tracks = [pista]
            if fuente == CONTINUACION:
                score = generar_midi(preparar_semilla(score), semilla)
    midi = pretty_midi.PrettyMIDI(io.BytesIO(score.dumps_midi()))
    fragmento = pretty_midi.PrettyMIDI(resolution=9600)
    inicio_fragmento = inicio
    if fuente in (CONTINUACION, DESDE_CERO):
        inicio_fragmento += min(
            (nota.start for pista in midi.instruments for nota in pista.notes), default=0
        )
    fin = inicio_fragmento + 32
    notas_libro = []

    for pista in midi.instruments:
        programa = pista.program if instrumento == -1 or pista.is_drum else instrumento
        pista_nueva = pretty_midi.Instrument(programa, is_drum=pista.is_drum)
        for nota in pista.notes:
            if nota.end <= inicio_fragmento or nota.start >= fin:
                continue
            pitch = nota.pitch if pista.is_drum else nota.pitch + tono
            if not 0 <= pitch <= 127:
                continue
            ataque = (max(nota.start, inicio_fragmento) - inicio_fragmento) / velocidad
            salida = (min(nota.end, fin) - inicio_fragmento) / velocidad
            pista_nueva.notes.append(pretty_midi.Note(nota.velocity, pitch, ataque, salida))
            notas_libro.append((round(ataque, 3), round(salida, 3), -1 if pista.is_drum else pitch, nota.velocity))
        if not pista_nueva.notes:
            continue

        controles_iniciales = {}
        for control in pista.control_changes:
            if control.time < inicio_fragmento and control.number in {1, 7, 10, 11, 64, 66, 67}:
                controles_iniciales[control.number] = control.value
            elif inicio_fragmento <= control.time < fin:
                tiempo = (control.time - inicio_fragmento) / velocidad
                pista_nueva.control_changes.append(pretty_midi.ControlChange(control.number, control.value, tiempo))
        pista_nueva.control_changes[:0] = [
            pretty_midi.ControlChange(numero, valor, 0)
            for numero, valor in controles_iniciales.items()
        ]
        curva_inicial = 0
        for curva in pista.pitch_bends:
            if curva.time < inicio_fragmento:
                curva_inicial = curva.pitch
            elif curva.time < fin:
                tiempo = (curva.time - inicio_fragmento) / velocidad
                pista_nueva.pitch_bends.append(pretty_midi.PitchBend(curva.pitch, tiempo))
        if curva_inicial:
            pista_nueva.pitch_bends.insert(0, pretty_midi.PitchBend(curva_inicial, 0))

        fragmento.instruments.append(pista_nueva)

    if not notas_libro:
        raise ValueError("Este fragmento no tiene notas. Ajusta el segundo de inicio.")

    fs = 16000
    audio = fragmento.fluidsynth(fs=fs) if hay_fluidsynth else fragmento.synthesize(fs=fs)
    if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
        raise ValueError("Este fragmento quedó sin audio.")
    datos = {
        "titulo": titulo,
        "fuente": fuente,
        "ajustes": f"{TIMBRES[instrumento]} · {tono:+d} semitonos · {velocidad:.2f}× · desde {inicio:g} s",
        "notas": sorted(notas_libro),
        "duracion": len(audio) / fs,
        "audio": Audio(audio, rate=fs).src_attr(),
    }
    if fuente in (CONTINUACION, DESDE_CERO):
        archivo_midi = io.BytesIO()
        fragmento.write(archivo_midi)
        datos["midi"] = b64encode(archivo_midi.getvalue()).decode("ascii")
        datos["nombre_midi"] = titulo[:90] + "-extension" if fuente == CONTINUACION else titulo
    return datos


class AtrilHTTP(BaseHTTPRequestHandler):
    def enviar(self, cuerpo, tipo, estado=200):
        self.send_response(estado)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def json(self, datos, estado=200):
        self.enviar(json.dumps(datos).encode(), "application/json; charset=utf-8", estado)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self.enviar((RAIZ / "atril.html").read_bytes(), "text/html; charset=utf-8")
        elif url.path == "/biblioteca":
            self.json({"obras": list(biblioteca), "timbres": list(TIMBRES.items()),
                       "timbres_disponibles": hay_fluidsynth, "fuentes": FUENTES})
        elif url.path == "/fragmento":
            self.responder_fragmento(url.query)
        else:
            self.json({"error": "Página no encontrada."}, 404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/fragmento":
            self.json({"error": "Página no encontrada."}, 404)
            return

        try:
            tamano = int(self.headers.get("Content-Length", 0))
        except ValueError:
            tamano = 0
        if not 0 < tamano <= 4 * 1024 * 1024:
            self.json({"error": "Elige un archivo MIDI de hasta 4 MB."}, 400)
            return

        contenido = self.rfile.read(tamano)
        if len(contenido) != tamano or not contenido.startswith(b"MThd"):
            self.json({"error": "No pude abrir el archivo. Elige un MIDI válido."}, 400)
            return
        self.responder_fragmento(url.query, contenido)

    def responder_fragmento(self, consulta, contenido=None):
        campos = {campo: valores[0] for campo, valores in parse_qs(consulta).items()}
        try:
            obra, fuente = campos.get("obra"), campos["fuente"]
            instrumento, tono = int(campos["instrumento"]), int(campos.get("tono", 0))
            velocidad, inicio = float(campos["velocidad"]), float(campos.get("inicio", 0))
            if fuente not in FUENTES or instrumento not in TIMBRES:
                raise ValueError("Selecciona una fuente y un timbre válidos.")
            if not (-12 <= tono <= 12 and 0.6 <= velocidad <= 1.4 and 0 <= inicio <= 6000):
                raise ValueError("Los ajustes están fuera del rango permitido.")

            midi_externo = None
            if contenido is not None:
                if fuente not in (PISTA_PIANO, MIDI_ORIGINAL):
                    raise ValueError("Abre archivos MIDI en Pista de piano o MIDI original.")
                nombre = Path(campos.get("nombre", "Archivo.mid").replace("\\", "/")).name
                if Path(nombre).suffix.lower() not in {".mid", ".midi"}:
                    raise ValueError("Elige un archivo con extensión .mid o .midi.")
                midi_externo = (nombre, contenido)
            elif fuente != DESDE_CERO and obra not in biblioteca:
                raise ValueError("Selecciona una obra de la biblioteca.")

            cantidad, temperatura = 224, 0.85
            if fuente == DESDE_CERO:
                cantidad = int(campos.get("cantidad", cantidad))
                temperatura = float(campos.get("temperatura", temperatura))
                if cantidad not in {128, 224, 320} or not 0.55 <= temperatura <= 1.2:
                    raise ValueError("La extensión o la variedad está fuera del rango permitido.")
            self.json(preparar_fragmento(
                obra, fuente, instrumento, tono, velocidad, inicio, cantidad, temperatura, midi_externo
            ))
        except (KeyError, ValueError, RuntimeError, OSError, EOFError, IndexError) as error:
            self.json({"error": str(error)}, 400)


def main():
    global biblioteca, mejor_modelo
    opciones = argparse.ArgumentParser(description="Abre Atril en el navegador.")
    opciones.add_argument("--port", type=int, default=8765)
    opciones.add_argument("--no-browser", action="store_true")
    args = opciones.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    ruta_modelo = RAIZ / "output/jupyter-notebook/modelo_midi.pt"
    pesos = torch.load(ruta_modelo, map_location=dispositivo, weights_only=True)
    mejor_modelo = ModeloMIDI(vocabulario, 64, pesos["unidades"], 0.3)
    mejor_modelo.load_state_dict(pesos["pesos"])
    mejor_modelo.eval()
    biblioteca = cargar_biblioteca()

    with HTTPServer(("127.0.0.1", args.port), AtrilHTTP) as servidor:
        url = f"http://127.0.0.1:{servidor.server_port}"
        print(f"Atril · {url} · {len(biblioteca):,} obras · LSTM de {pesos['unidades']} unidades", flush=True)
        if not args.no_browser:
            Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
