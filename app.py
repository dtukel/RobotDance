"""DansGenerator app: choose a song or a video, the trained model generates an RV-7FL dance, the robot model dances to it.

    py -3.12 app.py [--port 8770]      ->  http://localhost:8770/       (or double-click DansGenerator_baslat.cmd)

Local only (binds 127.0.0.1). Uploaded files stay in uploads/ on this computer.
Robot shapes: Mitsubishi CAD built locally (cad/make_cad_mesh.py, LOCAL ONLY, never distributed) or web/rv7fl_simple_mesh.js.
"""
import argparse
import json
import mimetypes
import re
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).parent
DANS = HERE.parent
WEB = HERE / "web"
UP = HERE / "uploads"
RES = HERE / "results"
# robot shapes for the viewer: Mitsubishi CAD built locally by cad/make_cad_mesh.py (never distributed), else the
# simplified shapes of web/rv7fl_simple_mesh.js
MESHES = [HERE / "cad" / "local" / "rv7fl_mesh.js", DANS / "sim" / "results" / "player" / "data" / "rv7fl_mesh.js",
          WEB / "rv7fl_simple_mesh.js"]
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
TEST_MUSIC = ["mBR0", "mPO1", "mLO2", "mMH3", "mLH4", "mKR2", "mJS3", "mJB5", "mHO5", "mWA0"]
GENRE = dict(BR="Break", PO="Pop", LO="Lock", MH="Middle Hip-hop", LH="LA Hip-hop", HO="House", WA="Waack",
             KR="Krump", JS="Street Jazz", JB="Ballet Jazz")
ALL_MUSIC = sorted(p.stem for p in (DANS / "data" / "aist_audio").glob("m*.wav"))
SITU = dict(sBM="temel (basic)", sFM="ileri (advanced)")
MAX_BYTES = 2 * 1024 ** 3
JOBS, LOCK = {}, threading.Lock()
RUN = threading.Semaphore(1)


def examples():
    out = []
    for m in TEST_MUSIC:
        p = DANS / "data" / "aist_audio" / f"{m}.wav"
        if p.exists():
            out.append(dict(id=f"aist:{m}", label=f"{GENRE[m[1:3]]} · {m} (eğitimde hiç duyulmadı)", kind="audio",
                            group="AIST · test şarkıları (model hiç duymadı)", m=m, genre=GENRE[m[1:3]], g="test"))
    for m in ALL_MUSIC:
        if m not in TEST_MUSIC:
            out.append(dict(id=f"aist:{m}", label=f"{GENRE.get(m[1:3], m[1:3])} · {m} (eğitimde kullanıldı)", kind="audio",
                            group="AIST · eğitim şarkıları", m=m, genre=GENRE.get(m[1:3], m[1:3]), g="train"))
    for sub in ("SoloVideo", "DuetVideo"):
        d = DANS / "sim" / "results" / "player" / sub
        for p in sorted(d.glob("*")) if d.exists() else []:
            if p.suffix.lower() in VIDEO_EXT:
                out.append(dict(id=f"vid:{sub}/{p.name}", label=f"video · {p.name}", kind="video", group="videolar", g="video"))
    return out


def example_path(eid):
    if eid.startswith("aist:") and eid[5:] in ALL_MUSIC:
        return DANS / "data" / "aist_audio" / f"{eid[5:]}.wav"
    if eid.startswith("vid:"):
        sub, name = eid[4:].split("/", 1)
        p = DANS / "sim" / "results" / "player" / sub / name
        if sub in ("SoloVideo", "DuetVideo") and "/" not in name and "\\" not in name and p.exists():
            return p
    raise ValueError("unknown example")


_DANCERS = {}


def dancers(music):
    """AIST++ dances of one AIST song (all sequences of the training data, also those of the test songs)"""
    if not _DANCERS:
        import numpy as np
        f = HERE / "cache" / "dataset_v4.npz"
        if not f.exists():                               # AIST++ data not installed: no dancer panel
            return []
        Z = np.load(f)
        meta, off = json.loads(str(Z["meta"])), Z["off"]
        for j, x in enumerate(meta):
            _DANCERS.setdefault(x["music"], []).append(dict(
                seq=x["seq"], frames=int(off[j + 1] - off[j]),
                label=f"dansçı {x['seq'].split('_')[3]} · {SITU.get(x['situation'], x['situation'])} · "
                      f"{(off[j + 1] - off[j]) / 30:.0f} s" + ("" if x.get("test") else " · eğitim verisi"),
                dn=x["seq"].split("_")[3], situ=x["situation"], sec=round((off[j + 1] - off[j]) / 30), train=not x.get("test")))
    return _DANCERS.get(music, [])


def keypoints(seq):
    """AIST++ 3-D keypoints (COCO 17, z up) at 30 fps, mm, for the middle panel"""
    import numpy as np
    dancers("")
    if not any(seq == d["seq"] for L in _DANCERS.values() for d in L):
        raise ValueError("unknown sequence")
    sys.path[:0] = [str(DANS / "sim"), str(HERE / "reproduce")]
    from dancesim import aist
    K = np.asarray(aist.load_keypoints(seq), float)[::2]
    return dict(fps=30, kp=np.round(1000 * K.reshape(len(K), -1)).astype(int).tolist())


def run_job(jid, path, seed, guidance, beat=True, opts=None):
    import generate as G
    J = JOBS[jid]

    def prog(msg):
        J["msg"] = msg
    try:
        with RUN:
            prog("model yükleniyor")
            res = G.generate(path, seed=seed, guidance=guidance, progress=prog, beat_layer_on=beat, **(opts or {}))
            out = G.save(res, RES / jid)
            J.update(state="done", msg="hazır", report=res["report"], result=f"/results/{jid}/dance.json",
                     csv=f"/results/{jid}/dance_joints_30Hz.csv", tcp=f"/results/{jid}/dance_tcp_30Hz.csv")
            (out / "source.txt").write_text(str(path), encoding="utf8")
    except Exception as e:                                   # noqa: BLE001
        J.update(state="error", msg=f"hata: {e}")


def start_job(path, seed, guidance, media_url, kind, beat=True, opts=None):
    jid = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    music = Path(path).stem if Path(path).parent == DANS / "data" / "aist_audio" else None
    JOBS[jid] = dict(id=jid, state="running", msg="sırada", media=media_url, kind=kind, name=Path(path).name,
                     music=music, trained=bool(music and music not in TEST_MUSIC))
    threading.Thread(target=run_job, args=(jid, path, seed, guidance, beat, opts), daemon=True).start()
    return jid


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _file(self, p):
        p = Path(p)
        if not p.is_file():
            return self.send_error(404)
        size = p.stat().st_size
        ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else size - 1
            elif m.group(2):
                a = max(0, size - int(m.group(2)))
            b = min(b, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with open(p, "rb") as fh:
            fh.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    return
                left -= len(chunk)

    @staticmethod
    def _inside(base, rel):
        p = (base / rel).resolve()
        return p if str(p).startswith(str(base.resolve())) else None

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._file(WEB / "index.html")
        if u.path == "/mesh.js":
            for m in MESHES:
                if m.exists():
                    return self._file(m)
            b = b"window.RVMESH=null;"
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            return self.wfile.write(b)
        if u.path == "/api/examples":
            return self._json(examples())
        if u.path == "/api/jobs":
            return self._json(sorted(JOBS.values(), key=lambda j: j["id"]))
        if u.path == "/api/dancers":
            return self._json(dancers(parse_qs(u.query).get("music", [""])[0]))
        if u.path == "/api/keypoints":
            try:
                return self._json(keypoints(parse_qs(u.query)["seq"][0]))
            except Exception:                                # noqa: BLE001
                return self.send_error(404)
        if u.path == "/api/model":
            ck = HERE / "checkpoints" / "dance_diffusion.pt"
            return self._json(dict(ready=ck.exists()))
        for pre, base in (("/media/up/", UP), ("/results/", RES), ("/web/", WEB)):
            if u.path.startswith(pre):
                p = self._inside(base, u.path[len(pre):])
                return self._file(p) if p else self.send_error(403)
        if u.path.startswith("/media/ex/"):
            try:
                return self._file(example_path(parse_qs(u.query)["id"][0]))
            except Exception:                                # noqa: BLE001
                return self.send_error(404)
        self.send_error(404)

    def do_POST(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        seed = int(qs.get("seed", ["0"])[0])
        guidance = float(qs.get("guidance", ["2.0"])[0])
        beat = qs.get("beat", ["1"])[0] != "0"
        opts = {k: qs.get(k, ["1"])[0] != "0" for k in ("holds", "chorus", "final_pose", "motifs", "turns")}
        st = qs.get("style", ["auto"])[0]
        opts["style"] = st if st in ("auto", "ballet", "other") else "auto"
        # v6 (experimental, default off): named figures, audience facing of J1, figure showcase
        opts["figures"] = qs.get("figures", ["0"])[0] != "0"
        opts["stage"] = qs.get("stage", ["0"])[0] != "0"
        sc = qs.get("showcase", ["0"])[0]
        opts["showcase"] = (True if sc == "all" else
                            ["step_serpentine", "step_circular", "step_midline", "step_diagonal"] if sc == "stepseq" else False)
        if u.path == "/api/generate_example":
            try:
                eid = qs["id"][0]
                p = example_path(eid)
            except Exception:                                # noqa: BLE001
                return self._json(dict(error="bilinmeyen örnek"), 400)
            kind = "video" if p.suffix.lower() in VIDEO_EXT else "audio"
            return self._json(dict(id=start_job(p, seed, guidance, "/media/ex/?id=" + eid, kind, beat, opts)))
        if u.path == "/api/generate":
            name = Path(qs.get("name", ["dosya"])[0]).name
            ext = Path(name).suffix.lower()
            if ext not in AUDIO_EXT | VIDEO_EXT:
                return self._json(dict(error=f"desteklenmeyen dosya türü {ext}"), 400)
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BYTES:
                return self._json(dict(error="dosya boş ya da çok büyük"), 400)
            UP.mkdir(exist_ok=True)
            safe = re.sub(r"[^\w.\-]+", "_", Path(name).stem)[:60] + ext
            dst = UP / f"{uuid.uuid4().hex[:8]}_{safe}"
            left = n
            with open(dst, "wb") as fh:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            kind = "video" if ext in VIDEO_EXT else "audio"
            return self._json(dict(id=start_job(dst, seed, guidance, "/media/up/" + dst.name, kind, beat, opts)))
        self.send_error(404)


class OneServer(ThreadingHTTPServer):
    """no address reuse: on Windows SO_REUSEADDR lets a second server bind the same port and the requests are then
    split between the two; SO_EXCLUSIVEADDRUSE makes the second start fail instead"""
    allow_reuse_address = False

    def server_bind(self):
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    url = f"http://localhost:{a.port}/"
    try:
        srv = OneServer(("127.0.0.1", a.port), H)
    except OSError:                                      # already running (e.g. the launcher double-clicked twice)
        print("DansGenerator zaten çalışıyor:", url, "- yalnız tarayıcı açılıyor.", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return
    print("DansGenerator:", url, "(Ctrl+C ile kapat)", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
