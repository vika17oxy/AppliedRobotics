# Gruppe 7 — Objektrekonstruktion (Neural Rendering, VLM) — Projektstatus

_Übergabedokument für die Weiterarbeit durch den Projektpartner. Stand: 19.11.2026._

_Abschnitte 2–7 sind das Arbeitsprotokoll in zeitlicher Reihenfolge und spiegeln den jeweiligen Stand wider. Aktueller Stand: Abschnitt 1 und Abschnitt 8._

---

## 0. Über das Projekt

Kursprojekt an der **FH Technikum Wien**, im Zweierteam bearbeitet. Die ursprüngliche
Frist für den Code war der 15.09.2026 — sie wurde verschoben (genaues neues Datum bitte
im Team klären). Das gesamte Projekt ist auf **3 Wochen** angelegt.

### Ziel (Endergebnis)

Die Nutzerin fotografiert ein beliebiges physisches Objekt aus mehreren Blickwinkeln
(**5–30 Fotos, weniger ist besser für die Bewertung der Methode**) und gibt eine
Textbeschreibung des Objekts an (zum Beispiel "the toy truck"). Das Programm soll:

1. Das Objekt aus diesen Fotos in 3D rekonstruieren.
2. Automatisch genau das beschriebene Objekt segmentieren und den Hintergrund entfernen.
3. Das Ergebnis als **STL** exportieren.
4. (Optional, ca. 10 % der Bewertung, "Evaluierung") Falls ein CAD-Referenzmodell
   existiert: die STL-Geometrie damit vergleichen (Chamfer-Distanz oder ähnlich).

### Geforderte Pipeline-Architektur (Methode ist fest vorgegeben)

```
Fotos (5–30) → Kameraposen schätzen (COLMAP, oder vorgegebene Posen)
   → 3D-Gaussian-Splatting-Szene trainieren (nerfstudio / splatfacto)
   → parallel: sprachgesteuerte Segmentierung — Grounding DINO + SAM2 → 2D-Maske per Text
   → Masken auf die Eingabebilder anwenden, VOR/WÄHREND dem Training (Hintergrund wird
     nie trainiert)
   → Mesh aus den gefilterten Gaussians extrahieren (ns-export gaussian-splat + Poisson)
   → Mesh nachbearbeiten (Open3D/trimesh: Bereinigung, Decimation, Watertight-Fix)
   → als STL exportieren
   → (optional) Chamfer-Distanz vs. CAD-Referenzmodell
```

**Methode: ausschließlich 3D Gaussian Splatting (NICHT NeRF, kein Methodenvergleich).**

---

## 1. Status nach Punkten der Aufgabenstellung

| # | Schritt | Status | Kommentar |
|---|---|---|---|
| 1 | 3DGS-Rekonstruktion (`ns-train splatfacto`) | ✅ fertig | mehrfach getestet, 7000 und 30000 Iterationen |
| 2 | Sprachgesteuerte Segmentierung (Text → Maske) | ✅ fertig (SAM2) | Grounding DINO + **SAM2**, erfolgreich und mehrfach reproduziert: 251/251 Masken |
| 3 | Masken werden vor dem Training angewendet | ✅ fertig | `ns-train ... --masks-path masks` |
| 4 | Mesh-Extraktion + STL-Export | ✅ fertig | truck: Gaussians → Poisson. Eigene Fotos: Voxel-Carving in `app/hull.py` (Silhouetten, Bodenebene, 3DGS-Tiefe) → wasserdichte STL |
| 5 | Evaluierung (Chamfer-Distanz) | ✅ fertig | Zwei gedruckte Objekte gegen ihre Original-STL, gleiche Parameter: Drache 1,01 mm (21 Fotos), Ritter 1,76 mm (18 Fotos), beide ≈ 1,1 % der Diagonale — Abschnitt 8, Punkt 2 |

**Gesamtbild:** Die Pipeline läuft Ende-zu-Ende auf eigenen Smartphone-Fotos (18–43 Fotos, vier Objekte) und als Web-App auf Colab. Gegen CAD geprüft an zwei gedruckten Objekten mit denselben Parametern: Der Fehler liegt bei etwa 1,1 % der Objektgröße. Grenzen: kein metrischer Maßstab, Dellen in texturlosen Flächen, verdeckte Konkavitäten bleiben gefüllt, der Untergrund muss texturiert und scharf im Bild sein.

---

## 2. Infrastruktur und Umgebung

- **Umgebung:** Google Colab, GPU **Tesla T4** (15 GB), über die Colab-Erweiterung mit
  **VS Code** verbunden. Kernel des Notebooks: System-Python 3.13 / torch 2.11 / CUDA 12.8.
- **Kaggle als Alternative:** Das kostenlose GPU-Kontingent von Colab ist begrenzt und war
  mehrfach erschöpft. Kaggle Notebooks bieten ebenfalls kostenlos GPU (T4×2, ca.
  30 Stunden/Woche) — Einstellungen dort: Accelerator = GPU T4×2, Internet = An. Wurde als
  Ausweichoption vorbereitet, aber am Ende meist doch mit Colab weitergearbeitet.
- **Kernproblem:** Nerfstudio 1.1.5 ist nicht direkt mit Python 3.13/torch 2.11
  kompatibel. Lösung: **eigenes venv `/content/nsenv`** mit Python 3.10; alle
  `ns-*`-Befehle laufen als Unterprozess über `/content/nsenv/bin/ns-train`.
- **Die Segmentierung (Grounding DINO + SAM2)** läuft dagegen **im Kernel** (Python 3.13 /
  torch 2.11), nicht im venv — dort wird eine aktuelle torch-Version gebraucht.
- **`/content` ist flüchtig — das ist das größte praktische Problem dieses Projekts.** Bei
  jedem Neustart/Timeout der Laufzeitumgebung geht *alles* verloren: venv, Datensatz,
  Masken, Trainingsergebnisse. Das ist über mehrere Tage hinweg **sehr häufig** passiert
  (nicht nur beim expliziten Neustart, auch scheinbar "von selbst" zwischen zwei
  Nachrichten im Chat, vermutlich durch Colab-Idle-Timeouts). Ein Neuaufbau von venv +
  Datensatz + Masken dauert **ca. 20–25 Minuten**.
- **Wichtigste Lehre daraus (siehe auch Abschnitt 6):** *Nicht* versuchen, das große venv
  (ca. 3,8 GB) als ein einziges Archiv auf Google Drive zu sichern — das ist mehrfach
  fehlgeschlagen, weil Colabs Drive-Mount große Dateien nur lokal gepuffert schreibt und
  bei Sitzungsende der Sync abbricht, ohne Fehlermeldung. Stattdessen: venv **bei jedem
  Neustart neu aufbauen** (automatisiert, ~10 Min., unkritisch), aber **kleine, wertvolle
  Zwischenergebnisse** (Masken, `.ply`-Exporte, fertige `.stl`-Dateien — jeweils nur
  einige MB) **sofort nach dem Entstehen** einzeln auf Drive kopieren und die
  Dateigröße direkt danach verifizieren.
- Es gibt ein **eigenständiges Notebook `C:\Users\HP\Downloads\pipeline_clean.ipynb`** mit
  Schritten, die sich selbst überspringen, wenn sie schon erledigt sind. Die Schritte
  darin sind als **Teil 1 bis Teil 8** durchnummeriert. In der Praxis wurde in den
  letzten Tagen aber oft direkt in Colab Schritt für Schritt gearbeitet
  (Ad-hoc-Zellen), nicht immer über dieses Notebook synchronisiert — die Notebook-Datei
  ist also nicht zu 100 % aktuell gegenüber dem, was tatsächlich zuletzt lief. Beim
  Weiterarbeiten am besten: aktuelle Zell-Inhalte aus diesem Dokument (Abschnitt 3–5)
  nehmen, nicht blind dem Notebook-Stand vertrauen.

### Rezept für das venv (Python 3.10 + nerfstudio), in Ausführungsreihenfolge

```bash
pip install -q uv
uv python install 3.10
uv venv --python 3.10 /content/nsenv
uv pip install --python /content/nsenv/bin/python "torch==2.1.2" "torchvision==0.16.2" --index-url https://download.pytorch.org/whl/cu118
uv pip install --python /content/nsenv/bin/python "setuptools<70" wheel
uv pip install --python /content/nsenv/bin/python "gsplat==1.4.0+pt21cu118" --index-url https://docs.gsplat.studio/whl/pt21cu118 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python /content/nsenv/bin/python "nerfstudio==1.1.5" open3d trimesh
uv pip install --python /content/nsenv/bin/python "numpy==1.26.4"
```

| Paket | Version | Warum genau so |
|---|---|---|
| Python (venv) | 3.10.21 | fertige gsplat-Wheels gibt es nur für cp310 |
| torch/torchvision | 2.1.2+cu118 / 0.16.2+cu118 | Version, für die Nerfstudio 1.1.5 geschrieben ist |
| setuptools | `<70` | torch 2.1.2 importiert in `cpp_extension.py` `pkg_resources.packaging`, das ab setuptools ≥70 fehlt |
| gsplat | `1.4.0+pt21cu118`, vorkompiliertes Wheel | Build aus dem Quellcode führt auf dem Colab-RAM zu OOM-Kill (exit 137); Installation mit `--index-strategy unsafe-best-match`, sonst findet uv das Wheel wegen Dependency-Confusion-Schutz nicht |
| nerfstudio | 1.1.5 | eine andere Auflösung fällt auf die alte Version 0.1.15 zurück, scheitert an `aiohttp==3.8.1` unter Python 3.13 |
| numpy | `1.26.4`, als LETZTES installieren | Abhängigkeiten ziehen sonst numpy 2.x → `_ARRAY_API not found` beim Import von torch |

### Datensatz

`truck` aus Tanks & Temples:
```bash
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip -O /content/tandt_db.zip
cd /content && unzip -q -o tandt_db.zip
```
→ `/content/tandt/truck/images/` (251 Aufnahmen, 979×546) + `/content/tandt/truck/sparse/0/`
(fertiges COLMAP-Modell).

**Fix für die Kameraparameter (für diesen Datensatz nötig, nur für den vollen
251-Bilder-Datensatz mit mitgeliefertem COLMAP-Modell — nicht nötig, wenn COLMAP-Posen
selbst neu berechnet werden, siehe Abschnitt 4):** `images/` ist auf 979×546 verkleinert,
aber `cameras.bin` (PINHOLE) enthält die Parameter der vollen Größe 1957×1091 →
`AssertionError` in nerfstudio. Behoben durch ein Skript mit
`nerfstudio.data.utils.colmap_parsing_utils` (`read_cameras_binary`/`write_cameras_binary`/
`Camera`): Breite/Höhe und fx, fy, cx, cy werden mit ~0.5 multipliziert, das Original wird
als `cameras.bin.orig` gesichert.

---

## 3. Was technisch umgesetzt wurde

### Teil 1 — Grundlauf ohne Segmentierung (ganze Szene, 7000 Iterationen)

```bash
yes | TORCHDYNAMO_DISABLE=1 /content/nsenv/bin/ns-train splatfacto \
  --data /content/tandt/truck --max-num-iterations 7000 --steps-per-save 2000 \
  --output-dir outputs --pipeline.model.cull-alpha-thresh 0.1 \
  colmap --images-path images --colmap-path sparse/0 --downscale-factor 1
```
Ca. 5 Minuten auf T4. → 466 517 Gaussians → Poisson (`depth=9`) → STL
`truck_scene.stl`: 115 479 Ecken / 228 999 Dreiecke, nicht wasserdicht (offene Kanten der
gesamten Szene, kein Hintergrund entfernt). Frühester Prototyp, nur zur Machbarkeitsprüfung.

### Teil 2 — Objektsegmentierung mit Grounding DINO + SAM2

Läuft **im Kernel** von Colab (transformers, aktuelle torch-Version). Ursprünglich mit
**SAM v1** umgesetzt, dann auf **SAM2** umgestellt, weil die Aufgabenstellung SAM2 explizit
vorgibt — SAM2 ist die aktuell verwendete, produktive Version:

- `IDEA-Research/grounding-dino-base` — Bounding Box per Text (Standard: `"a truck."`,
  Fallback `"object. vehicle. truck."` bei leerem Ergebnis), Schwelle 0.3/0.22, Boxen
  außerhalb von 2–99 % der Bildfläche werden verworfen.
- `facebook/sam2-hiera-large` (`Sam2Model`/`Sam2Processor`, HuggingFace `transformers`) —
  Maske pro Box (mehrere Kandidaten, der mit höchstem IoU wird genommen), Masken mehrerer
  Boxen werden vereinigt.
- **API-Unterschied zu SAM v1** (wichtig, falls der Code nochmal angepasst wird):
  `Sam2Processor` liefert — anders als `SamProcessor` bei SAM v1 — keinen Schlüssel
  `reshaped_input_sizes`. `post_process_masks(masks, original_sizes, ...)` braucht dort
  nur `original_sizes`.
- Ergebnis (mehrfach reproduziert, zuletzt 17.09.2026): **251/251 Masken**, 0 Aufnahmen
  ohne Box, ca. 6 Minuten auf T4.
- **Format-Hinweis:** Der Nerfstudio-1.1.5-COLMAP-Parser baut den Maskenpfad als
  `data/masks_path/<image_name>` **mit erzwungenem `.with_suffix(".png")`** — die Maske
  muss `<stem>.png` heißen, unabhängig von der Dateiendung des Originalbildes.

**Vollständiger Code** (Modelle laden + Masken erzeugen) liegt in `pipeline_clean.ipynb`,
Teil 4, und ist außerdem als Ad-hoc-Zellen mehrfach im Chat-Verlauf dokumentiert.

### Teil 3 — Training mit Masken + Mesh nur vom Objekt

Gleicher Befehl wie Teil 1, zusätzlich `--masks-path masks`:
```bash
yes | TORCHDYNAMO_DISABLE=1 /content/nsenv/bin/ns-train splatfacto \
  --data /content/tandt/truck --max-num-iterations 7000 --steps-per-save 2000 \
  --output-dir outputs_masked --pipeline.model.cull-alpha-thresh 0.1 \
  colmap --images-path images --colmap-path sparse/0 --masks-path masks --downscale-factor 1
```

**Mesh-Skript** (Open3D + trimesh, Vorlage für alle weiteren Läufe in diesem Projekt):
```python
pcd = o3d.io.read_point_cloud(ply)
pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
# größter zusammenhängender Cluster per DBSCAN entfernt Ausreißer/Hintergrundreste:
nn_dists = [...]  # Median-Nachbarabstand über eine Stichprobe der Punkte
labels = np.array(pcd.cluster_dbscan(eps=5*median_nn, min_points=10))
pcd = pcd.select_by_index(np.where(labels == np.bincount(labels[labels>=0]).argmax())[0])
pcd.estimate_normals(...); pcd.orient_normals_consistent_tangent_plane(30)
mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10)
mesh.remove_vertices_by_mask(dens <= np.quantile(dens, 0.1))
# + remove_degenerate_triangles / remove_duplicated_vertices / remove_duplicated_triangles
# + remove_non_manifold_edges / compute_triangle_normals
# danach in trimesh: fill_holes() + fix_normals() + process(validate=True)
```

**Es gibt mehrere Versionen dieses "vollständigen" Ergebnisses aus verschiedenen
Sitzungen — wichtig für die Übergabe, welche davon noch existiert:**

| Datei | Segmentierung | Iterationen | Ecken / Dreiecke | Bounding Box | Noch vorhanden? |
|---|---|---|---|---|---|
| `truck_object_30k.stl` | SAM v1 | 30 000 | 176 537 / 342 342 | 1.055 × 0.426 × 0.325 | ✅ ja — lokal `C:\Users\HP\Downloads\` und Drive `nerf_day2_30k/` |
| `truck_object.stl` (14.09.) | SAM2 | 7 000 | 216 950 / 421 559 | 1.068 × 0.434 × 0.365 | ❌ nein — nur in Colab existiert, nie gesichert, durch Sitzungsverlust weg. Nur die Zahlen sind noch bekannt. |
| `truck_object_ref.stl` (17.09., aktuell) | SAM2 | 7 000 | 222 017 / 430 796 | *(nicht separat gemessen)* | ✅ ja — Drive `nerf_cache/truck_object_ref.stl` |

Alle drei sind sich in Proportion und Gaußzahl sehr ähnlich (SAM2 reproduziert SAM v1
zuverlässig) — als **aktuelle Referenz für Weiterarbeit `truck_object_ref.stl` verwenden**,
das ist die einzige aktuelle SAM2-Version, die tatsächlich noch als Datei existiert.
`watertight=False` bei allen drei: die Unterseite des Objekts wurde nie fotografiert,
Poisson kann sie nicht ergänzen. Reparatur wäre ein manueller Schritt in
Blender/MeshLab/Meshmixer, nicht in Colab gemacht (siehe Abschnitt 8).

*(Hinweis: Die installierte `trimesh`-Version hat keine Methoden
`remove_duplicate_faces()`/`remove_degenerate_faces()` — stattdessen
`mesh.process(validate=True)` verwenden.)*

### Teil 4 — Interaktiver 3D-Viewer

Eine Webseite mit Three.js-Viewer wurde erstellt (STL als Vertex-Positionen in
Base64-JSON) — zeigt `truck_object_30k.stl` (die SAM-v1-Version), mit der Maus drehbar,
mit Pipeline-Schema und einem ehrlichen Hinweis, was das Ergebnis ist und was nicht (kein
trainiertes Bild→CAD-Modell, sondern eine Optimierung pro Szene; STL ist kein
parametrisches CAD). Sie ist nicht öffentlich; für Dritte stattdessen direkt die
`.stl`-Datei schicken (z. B. mit einem lokalen STL-Viewer oder Blender öffnen).

---

## 4. Sparse-View-Test: funktioniert die Pipeline mit 5–30 Fotos?

Die Aufgabenstellung zielt auf 5–30 Fotos ab; Teil 1–4 oben wurden mit 251 geprüft.

### 4a. Erster Test: vorgegebene Posen, nur subsampled (12/24 Fotos)

Aus den exakten Posen des vollständigen 251-Bilder-COLMAP-Modells wurden **12 und 24
Aufnahmen** ausgewählt (bewusst mit vorhandenen, "geschummelten" Posen — um die Frage
"hält 3DGS+Maske bei wenigen Blickwinkeln?" von der separaten Frage "findet COLMAP selbst
Posen bei wenigen echten Fotos?" zu trennen).

| Aufnahmen | Maske | Gaussians | Nach DBSCAN | Bounding Box (L×B×H) | Bewertung |
|---|---|---|---|---|---|
| 12 | nein | 339 218 | 83 320 | 1.70 × 1.61 × 0.61 | unlesbarer Fleck, mit dem Boden verschmolzen |
| 12 | ja | 84 703 | 42 879 | 1.22 × 0.51 × 0.40 | Proportionen erkennbar, aber grob (~15–20 % Abweichung) |
| 24 | ja | 104 500 | 55 276 | 1.16 × 0.50 × 0.39 | am nächsten am Referenzwert (~9–15 % Abweichung) |
| 251 (Referenz) | ja | 116 351 | 69 980 | 1.06 × 0.43 × 0.33 | sauber |

**Schlussfolgerungen:** Die Maske ist bei wenigen Aufnahmen unverzichtbar (ohne sie
zerfällt die Geometrie komplett). Mit Maske steigt die Genauigkeit mit der Anzahl der
Aufnahmen. 12 Fotos (untere Grenze der Aufgabenstellung) sind bereits problematisch —
Empfehlung für den Bericht: **20–30 Fotos** anstreben, nicht das Minimum von 5.

### 4b. Zweiter Test: echtes COLMAP ohne vorgegebene Posen (20/30 Fotos)

Das oben offen gelassene Risiko wurde geprüft: `ns-process-data images
--matching-method exhaustive --no-gpu` (mit `QT_QPA_PLATFORM=offscreen`, siehe Abschnitt 6
für die Fehlerursachen) auf zufällig ausgewählten Rohbildern aus dem 251-Bilder-Datensatz,
**ganz ohne vorgegebene Posen** — das entspricht am ehesten dem echten Nutzungsszenario.

| Fotos | Versuch | Von COLMAP registriert | Quote |
|---|---|---|---|
| 20 | 1 (15./16.09.) | 15 | 75,0 % |
| 20 | 2 (17.09., andere Sitzung) | 4 | 20,0 % |
| 30 | 1 (15./16.09.) | 22 | 73,3 % |
| 30 | 2 (17.09., andere Sitzung) | 22 | 73,3 % |

**Zwei wichtige Ergebnisse:**
1. Von 20 auf 30 Fotos zu erhöhen hat die Registrierungsquote **nicht** verbessert
   (~75 % bei beiden). Das Problem liegt nicht primär an der Foto-**Anzahl**, sondern
   daran, dass eine **zufällige** Teilmenge aus einer dichten, video-artigen Aufnahme
   große Sprünge im Blickwinkel/Belichtung zwischen benachbarten Bildern hat — genau das
   bringt COLMAP-Matching zum Scheitern. Eine echte Nutzerin, die bewusst gut verteilte
   Fotos rund um ein Objekt aufnimmt, sollte besser abschneiden — **aber das ist nicht
   getestet**, würde eine echte Fotoaufnahme brauchen (siehe Abschnitt 8).
2. **COLMAP ist bei n=20 nicht deterministisch:** derselbe 20-Bilder-Satz ergab beim
   zweiten Versuch nur 4/20 statt 15/20 registrierte Bilder (RANSAC-basierte
   Verfahrensschritte in COLMAP sind nicht exakt reproduzierbar). Bei n=30 war das Ergebnis
   dagegen beide Male identisch (22/30) — stabiler, vermutlich weil mehr Bildpaare mehr
   Redundanz für die Bündelausgleichung liefern. **Für den Bericht wichtig:** ein einzelner
   Testlauf ist nicht unbedingt repräsentativ, v. a. bei kleinerem n.

---

## 5. Evaluierung (Chamfer-Distanz)

Die Aufgabenstellung sieht optional (~10 % der Bewertung) einen Vergleich der
rekonstruierten STL-Geometrie mit einem **externen CAD-Referenzmodell** vor. Das war
nicht direkt umsetzbar:

- Kein physisches Objekt mit auffindbarem CAD/STL-Modell war verfügbar.
- Zufällige Internetfotos verschiedener LKWs wurden bewusst verworfen — Photogrammetrie
  braucht mehrere Fotos **desselben** physischen Objekts, nicht verschiedener Exemplare.
- Der wissenschaftliche Standard-Benchmark für sowas (DTU-MVS-Datensatz) erfordert einen
  manuellen Download von einer älteren Uni-Webseite plus ein eigenes Ausrichtungsprotokoll
  (ObsMask, ICP mit vorgegebener Transformation) — als zu aufwändig/riskant eingeschätzt
  angesichts der ohnehin sehr instabilen Colab-Umgebung (siehe Abschnitt 2).
- Selbst ein CAD-Modell herunterladen und daraus synthetische Fotos rendern (z. B. mit
  Open3D headless) wäre möglich gewesen, birgt aber ein ähnliches Risiko wie die
  OpenGL-Probleme, die schon beim COLMAP-Test aufgetreten sind (Abschnitt 6).

**Gewählter Ersatz-Ansatz (Selbstvergleich/Proxy, mit der Nutzerin abgestimmt):** Die
volle 251-Foto-Rekonstruktion (`truck_object_ref.stl`) dient als Pseudo-Referenz. Die
Sparse-Rekonstruktion aus dem 30-Foto-COLMAP-Test (Abschnitt 4b, 22 registrierte Bilder,
3000 Iterationen, `sparse30_object.stl`, 126 168 Ecken / 245 182 Dreiecke) wird damit
verglichen.

**Methode:**
1. Von beiden Meshes je ~30 000 Oberflächenpunkte sampeln.
2. Zentrieren und auf Einheitsradius normalisieren (nötig, weil jede COLMAP-Rekonstruktion
   einen willkürlichen eigenen Maßstab/Ursprung hat).
3. Gierbrute-Force-Suche über Rotationswinkel um die Hochachse (0–345° in 15°-Schritten),
   jeweils mit ICP verfeinert, bester Winkel nach ICP-RMSE gewählt (hier: 150°).
4. Finaler ICP-Verfeinerungsschritt.
5. Bidirektionale Chamfer-Distanz: mittlerer nächster-Nachbar-Abstand in beide Richtungen.

**Ergebnis:** ICP-Inlier-RMSE nach Ausrichtung = **0,0263** (die gut zueinander passende
Kernform ist auf ~2,6 % der Objektgröße genau ausgerichtet). Bidirektionale
**Chamfer-Distanz = 0,2497** (normalisiert auf die Objektgröße) — deutlich höher als die
RMSE, das heißt: die Grundform stimmt gut überein, aber ein erheblicher Teil der
Sparse-Geometrie (Rauschen, fehlende/zusätzliche Bereiche) weicht stark von der Referenz
ab. Passt zur qualitativen Einschätzung aus Abschnitt 4a ("grob, aber LKW-förmig").

**Wichtig für den Bericht:** Das ist **kein** Vergleich mit einem externen CAD-Modell wie
im Aufgabentext beschrieben, sondern ein Selbstkonsistenz-Test gegen die eigene beste
Rekonstruktion. Im Bericht sollte diese Einschränkung transparent benannt werden (siehe
auch Abschnitt 8, Punkt 2).

---

## 6. Bekannte Probleme (Lösungen geprüft, keine Zeit erneut investieren)

| Symptom | Ursache | Lösung |
|---|---|---|
| `pip install nerfstudio` installiert 0.1.15, scheitert an `aiohttp==3.8.1` | Python 3.13 im Kernel | venv mit Python 3.10 + `nerfstudio==1.1.5` explizit |
| `AssertionError: image (979,546) != camera (1957,1091)` | Bilder verkleinert, cameras.bin nicht | cameras.bin neu schreiben (Abschnitt 2) |
| `torch._dynamo`-Fehler beim Trainingsstart | JIT-Kompilierung des Graphen | `TORCHDYNAMO_DISABLE=1` |
| `ModuleNotFoundError: pkg_resources` / `from pkg_resources import packaging` | setuptools ≥70 | `setuptools<70` im venv |
| `ninja: build stopped` / `FAILED [code=137] Killed` beim Import von gsplat | Build der CUDA-Kernel aus dem Quellcode → OOM | Python 3.10 + vorkompiliertes Wheel `gsplat==1.4.0+pt21cu118` |
| uv: `No solution ... gsplat==1.4.0+pt21cu118` | Schutz von uv vor Dependency-Confusion | `--index-strategy unsafe-best-match` |
| `Failed to initialize NumPy: _ARRAY_API not found` | numpy 2.x, torch für 1.x gebaut | `numpy==1.26.4` als letzten Schritt installieren |
| `AttributeError: 'Trimesh' object has no attribute 'remove_duplicate_faces'` | Methode in dieser trimesh-Version umbenannt/entfernt | `mesh.process(validate=True)` verwenden |
| `KeyError: 'reshaped_input_sizes'` bei SAM2-Maskenerzeugung | `Sam2Processor` liefert diesen Schlüssel nicht (anders als SAM-v1-`SamProcessor`) | `post_process_masks(masks, original_sizes)` ohne den dritten Parameter aufrufen |
| "Server Colab GPU T4 has been removed" / "Failed to start the Kernel" / Buttons reagieren nicht | bekannter Fehler vscode-jupyter #17094, oder die Laufzeitumgebung wurde wirklich beendet | Notebook-Tab schließen und neu öffnen; wenn das nicht hilft — neue Laufzeitumgebung, alles neu aufbauen |
| "Unable to assign server. Insufficient quota" | kostenloses GPU-Kontingent von Colab aufgebraucht | warten (Kontingent erneuert sich meist am nächsten Tag) oder auf Kaggle ausweichen |
| `colmap feature_extractor` stürzt ab: `qt.qpa.plugin: Could not load ... "xcb"` | Qt-Plugin-Konflikt mit den Qt-Dateien von `opencv-python` in der headless-Umgebung (kein X11-Display) | `QT_QPA_PLATFORM=offscreen` vor dem Befehl setzen |
| `colmap feature_extractor` stürzt ab: `Check failed: context_.create()` (OpenGL) | `--SiftExtraction.use_gpu 1` (Standard) versucht einen OpenGL-Kontext zu öffnen; das apt-Paket `colmap` hat kein CUDA, headless gibt es keinen OpenGL-Kontext | zusätzlich `--no-gpu` an `ns-process-data` übergeben |
| `nerfstudio-data`-Parser lehnt `--masks-path` ab | Dieses Argument gibt es nur beim `colmap`-Parser, nicht bei `nerfstudio-data` | bei einem bereits mit `ns-process-data` verarbeiteten Ordner den `colmap`-Parser mit Pfad `colmap/sparse/0` verwenden (nicht `nerfstudio-data`) |
| Großer Cache-Ordner (venv, 3,8 GB) auf Drive "erfolgreich gespeichert", aber beim nächsten Mal weg | Colabs Drive-FUSE-Mount schreibt zunächst nur lokal gepuffert; endete die Laufzeitumgebung vor Sync-Ende, ist die Datei verloren, obwohl `os.path.getsize()` lokal Erfolg zeigte | **nur kleine Dateien (Masken, `.ply`, `.stl`, jeweils einzeln, wenige MB) auf Drive cachen**, das venv selbst jedes Mal neu bauen (siehe Abschnitt 2) |
| STL-Datei nach `o3d.io.write_triangle_mesh` leer/kaputt, `trimesh.load()` gibt eine `Scene` statt `Trimesh` zurück | `mesh.compute_triangle_normals()` vor dem Schreiben vergessen | diesen Aufruf immer vor `write_triangle_mesh` einfügen |

---

## 7. Ordner für die Übergabe an den Kollegen

Das ist die Liste, was übergeben werden sollte und wo es liegt.

### Google Drive

| Ordner | Inhalt | Wichtig? |
|---|---|---|
| `MyDrive/nerf_cache/` | **Aktuellster Stand (17.09.):** `masks_251.tar.gz` (alle 251 SAM2-Masken, 750 KB), `splat_251_ref.ply` (Gaussian-Export der vollen Referenz, 29,8 MB), `truck_object_ref.stl` (aktuelle Referenz-STL, SAM2, 7000 Iter.), `sparse30_processed.tar.gz` (COLMAP-Ergebnis für den 30-Foto-Sparse-Test), `splat_sparse30.ply`, `sparse30_object.stl` (Sparse-Rekonstruktion, 30 Fotos) | ⭐ **Wichtigster Ordner, hier weiterarbeiten** |
| `MyDrive/nerf_day1/` | Erster Prototyp, ganze Szene ohne Maske, 7000 Iter. | niedrig — nur zur Historie |
| `MyDrive/nerf_day2/` | Erster maskierter Lauf (SAM v1), 7000 Iter. | niedrig — überholt |
| `MyDrive/nerf_day2_30k/` | SAM-v1-Referenzlauf, 30000 Iter., `truck_object_30k.stl` | mittel — bisher bester/vollständigster Einzellauf, aber mit altem SAM v1 |

### Lokal (`C:\Users\HP\Downloads\...`)

| Datei/Ordner | Inhalt | Wichtig? |
|---|---|---|
| `notebooks/photos_to_stl.ipynb` | **Saubere allgemeine Pipeline** für eigene Fotos (Fotos + Textprompt → STL), aus dem Figur-Lauf 2026-10-25 | hoch — Ausgangspunkt für neue Objekte |
| `pipeline_clean.ipynb` | Vollständiges Arbeits-/Experimentprotokoll (truck, Sparse-View, Chamfer, ABO, Figur) mit Ausgaben | hoch — Nachweis aller Experimente |
| `results/truck/` | `truck_object_30k.stl`, `truck_object_30k_watertight.stl`, `truck_positions.json` (Hilfsdaten 3D-Viewer) | mittel |
| `results/abo_chair/` | ABO-Sessel-STLs (dense, N=30) — geometrisch unbrauchbar, nur Nachweis | niedrig |
| `notebooks/archive/pipeline_v1.ipynb` | Alter Verlaufs-Notebook (SAM v1) | nicht mehr relevant |
| `PROJECT_STATUS.md` | Dieses Dokument | hoch — zuerst lesen |

### Wichtig: Drive-Freigabe nicht vergessen

Die obigen Google-Drive-Ordner sind nur für das eigene Google-Konto sichtbar. **Vor der
Übergabe die Ordner `nerf_cache/`, `nerf_day1/`, `nerf_day2/`, `nerf_day2_30k/` (oder
gleich den ganzen `MyDrive`-Bereich, falls einfacher) explizit mit dem Google-Konto des
Kollegen teilen** (Rechtsklick → Freigeben) — sonst kann er trotz korrekter Pfadangaben
nichts davon öffnen.

### Sonstiges

- **3D-Viewer:** zeigt `truck_object_30k.stl`, nicht öffentlich; dem Kollegen
  stattdessen die `.stl`-Datei direkt schicken.

---

## 8. Was noch zu tun bzw. zu prüfen ist

1. **Echter Fototest mit einem selbst fotografierten Objekt.** ✅ **Erledigt (2026-10-25):
   eigene Fotos → STL.** 3D-gedruckte Figur (schwarzes PLA),
   43 eigene iPhone-Fotos (4032×3024 → 1200×1600, EXIF-gedreht), Rundgang auf drei Höhen,
   gesprenkelter Boden. **COLMAP: 43/43 registriert** (exhaustive, `--no-gpu`), **Masken
   43/43** mit Prompt `"a figurine."`. Saubere Pipeline: `notebooks/photos_to_stl.ipynb`.
   Lehre aus dem ABO-Fehlschlag bestätigt: Kamera bewegen statt Objekt drehen + texturierter
   Untergrund → COLMAP findet alle Posen. Wichtig: Fotos als Datei übertragen — per Messenger
   komprimierte Bilder (960×1280, ohne EXIF) kamen zuerst an und wurden ersetzt.
   Training 7000 Iter. → 125 573 Gaussians. **Mesh wie bei truck (DBSCAN) unbrauchbar:**
   Hintergrund-Gaussians (aus der COLMAP-Initialisierung, durch Masken nur nicht trainiert, aber
   nicht gelöscht) mit der Figur zu einem Cluster verwachsen, Bounding Box 3,1×3,0×2,1. **Neu:
   Masken-Carving** — Gaussian-Zentren in alle Kameras projizieren (Kameras + Gaussians aus
   derselben `eval_setup`-Pipeline), behalten nur bei ≥ 90 % Ansichten innerhalb der Maske,
   ≥ 10 Ansichten sichtbar, Opazität > 0,1 → 31 038 Gaussians → Poisson (Normalen per k-NN, da
   Szene ohne Maßeinheit) → `figurine_object_carved.stl`, 102 842 Ecken / 199 253 Dreiecke,
   Bounding Box 0,83×0,63×0,84, nicht watertight (Unterseite). Figur klar erkennbar; Beine
   (schwarz, matt, oft im Schatten) dünner und lückenhafter als der Torso.
   Da die Figur 3D-gedruckt ist, gibt es eine Druck-STL → echte CAD-Evaluierung möglich (Punkt 2).

   *Vorheriger Versuch (2026-10-02), ⚠️ technisch durchgelaufen, Ergebnis unbrauchbar:*
   Damals waren eigene Fotos nicht möglich. Stattdessen: **Amazon Berkeley Objects (ABO)**, CC BY 4.0,
   (c) Amazon.com — echte (nicht gerenderte) Turntable-Fotos eines Sessels ("Ravenna Home
   Radford Modern Curved", item_id `B07F2X8K62`, 72 Fotos, Schritt 5°). Abschnitt 9 im
   Notebook. **COLMAP scheitert auf diesen Fotos komplett** (nur 2/72 bzw. 2/30 Bilder
   gematcht, sowohl mit exhaustive als auch sequential matching) — der reinweiße
   Studio-Hintergrund gibt SIFT keine Ankerpunkte, und die Kamera steht fest (nur das Objekt
   dreht sich), was klassisches SfM strukturell erschwert. Workaround: Kamera-Posen direkt
   aus dem bekannten Drehwinkel (`azimuth` im Dateinamen) berechnet (klassische
   `pose_spherical`-Kreisbahn, Radius/Höhe/FOV **geraten**, keine echten Kameradaten
   verfügbar) und nerfstudio als fertiges `transforms.json` übergeben (dokumentierter Weg
   ohne COLMAP). Training lief fehlerfrei durch (dense/N=30/N=20, jeweils jobs completed),
   STL-Export ebenso — **aber die resultierende Geometrie ist bei visueller Kontrolle kein
   Sessel, sondern eine flache, verrauschte Scheibe** (Bounding-Box z. B. 8,0×8,3×2,8 bei
   dense — rund 3× breiter als hoch, obwohl der echte Sessel laut CAD-Extent eher würfelig
   ist: 0,72×1,10×0,86 m). Die geratenen Kameraparameter waren offensichtlich zu ungenau für
   eine korrekte Rekonstruktion. Geplanter nächster Schritt: `ns-train` mit
   `--pipeline.model.camera-optimizer.mode SO3xR3` — nerfstudios eingebaute
   Posen-Verfeinerung während des Trainings (Gradientenabstieg korrigiert die groben
   Start-Schätzwerte selbst), statt Radius/Höhe/FOV von Hand weiter zu raten. Noch nicht
   getestet (Colab-GPU-Kontingent am 2026-10-02 erschöpft).
2. **Echte CAD-Evaluierung.** ✅ **Erledigt (2026-10-29) mit eigenem Druckobjekt.** Dragon Page Holder
   (MakerWorld, schwarze Platte + goldener Drache), 21 eigene Fotos (36 Dateien, 15 Duplikate), Web-App auf Colab.
   Segmentierung erfasste nur den goldenen Drachen → Vergleich mit den Drache-Teilen des CAD (Komponenten 0,1,3,4):
   **Chamfer 1,71 mm** (2,4 % der Diagonale), F-Score 0,44 / 0,69 / 0,95 bei 1 / 2 / 5 mm; ganzes Objekt 2,79 mm.
   Ausrichtung: Ähnlichkeitstransformation, 24 PCA-Starts + **symmetrisches** ICP mit Skalierung (einseitiges ICP
   ließ den Maßstab kollabieren: Rekonstruktion schrumpfte auf ein Teilstück, Chamfer scheinbar 0,4 mm / 14 mm).
   Selbsttest 0,14 mm. Skript `eval/chamfer_eval.py`, Bild `docs/images/dragon_eval.png`.
   **Verbessert (2026-11-02), v4: Chamfer 1,01 mm gegen das ganze Objekt** (F-Score 0,69/0,84/0,99 bei 1/2/5 mm).
   Drei Änderungen: (a) Prompt mit zwei Teilen „a gold dragon. a black plate“ → Grounding DINO liefert zwei Boxen,
   SAM2-Masken werden vereinigt → Platte ist drin; (b) `hull.py` schneidet alles unter der **Bodenebene** ab
   (RANSAC auf Hintergrund-Gaussians, Normale zu den Kameras; vorher war die Rekonstruktion 2–3× zu dick, weil die
   Unterseite nie gesehen wird); (c) **Tiefe aus 3DGS**: Voxel ist frei, wenn ≥ 80 % der Ansichten mit verlässlicher
   Tiefe (Akkumulation > 0,5, in der Maske) dahinter sehen (Toleranz 6 Voxel) + Opening, größte Komponente,
   Hohlräume füllen. Die Regel „2 beliebige Ansichten“ zerfetzte die texturlose schwarze Platte (v2), deshalb Anteil.
   Parameter aus 4 Varianten auf diesem Objekt gewählt (Überanpassungsrisiko). Weißer Hintergrund: COLMAP scheitert
   (wie ABO) — Hintergrund mit Muster nötig. Messenger-Duplikate/Querformat werden in `prepare_photos` behandelt.
   **Zweites Objekt (2026-11-19): gedruckter Ritter**, 98 × 93 × 94 mm, 18 Fotos, Web-App auf Colab, Parameter
   unverändert: **Chamfer 1,76 mm = 1,07 % der Diagonale** (Drache 1,10 %), F-Score 0,45 / 0,72 / 0,94, Median
   1,12 mm. Das Überanpassungsrisiko ist damit entkräftet. Fehlerquellen: (a) Wulst bis 15 mm unter der Standfläche
   (7 % der Oberfläche); der Bodenschnitt griff offenbar nicht, Ursache ungeklärt, weil das Colab-Log verloren ist.
   (b) Verdeckte Konkavitäten (Umhang innen, zwischen Armen und Rumpf), da alle Fotos aus einer Höhe aufgenommen
   wurden. Ergebnis `results/warrior/`, Abbildungen `docs/images/warrior_eval.png`, `deviation_violin.png`.
   Referenz-STL ist Fremddatei (`obj_1_CAVAGLIERE.stl`), nicht im Repository.

   *Älterer Versuch (ABO-Sessel), ⚠️ nicht aussagekräftig:* Dasselbe
   ABO-Objekt hat ein echtes CAD-Modell (glTF/glb, `3dmodels/original/2/B07F2X8K62.glb`).
   Abschnitt 9b berechnet Chamfer-Distanz (Normierung, Rotationssuche, ICP) gegen diese
   **externe** Referenz: dense 0,2236 (ICP-RMSE 0,0273), N=30 0,2355 (0,0279), N=20 0,2132
   (0,0283) — Werte in ähnlicher Größenordnung wie der Selbstvergleichs-Proxy aus Abschnitt 5,
   **aber** da die zugrundeliegende Geometrie (Punkt 1) nachweislich kein Sessel ist, sind
   diese Zahlen mit Vorsicht zu interpretieren: die Chamfer-Distanz nach Skalennormierung
   kann für eine flache, verrauschte Form zufällig in einem "plausibel aussehenden" Bereich
   landen, ohne dass die Rekonstruktion tatsächlich stimmt. Vor einer Verwendung im Bericht
   sollte der camera-optimizer-Versuch (Punkt 1) abgeschlossen und mit neuen,
   geometrisch plausiblen STLs neu gerechnet werden. Lizenz: CC BY 4.0 — bei
   Abgabe/Veröffentlichung Attribution an Amazon.com angeben (siehe Markdown-Zelle im
   Notebook).
3. **20-Foto-Sparse-Test mit Chamfer-Distanz (truck) nachholen.** ⚠️ **Vorbereitet, wartet auf
   Colab-Ausführung.** Neuer Abschnitt **„10. Powtor: n=20 sparse-view truck"** im Notebook:
   automatische Retry-Schleife (bis zu 5 COLMAP-Versuche hintereinander auf denselben 20
   Fotos, COLMAP selbst ist nicht-deterministisch), behält den besten Versuch, trainiert
   und meshed ihn, und berechnet dieselbe Chamfer-Distanz wie für n=30 gegen
   `truck_object_ref.stl`.
4. **Watertight-Reparatur des Mesh.** ✅ **Erledigt (2026-09-30), lokal ohne Colab.**
   `truck_object_30k.stl` (Poisson+DBSCAN, nicht wasserdicht, 176 537 Ecken) lokal mit
   `pymeshfix` (`joincomp=True, remove_smallest_components=False`) repariert →
   `truck_object_30k_watertight.stl`: 280 022 Ecken / 560 156 Dreiecke,
   **watertight=True**, 1 zusammenhängende Komponente, konsistente Normalen-Orientierung,
   plausibles Volumen (0,047 m³ bei Bbox 1,05×0,40×0,32 m). Euler-Zahl -56 (statt der
   für ein einfaches geschlossenes Objekt erwarteten 2) — deutet auf viele kleine, beim
   Schließen der komplexen Bodenöffnung entstandene Mikro-„Henkel" hin statt auf grobe
   Fehler; visuell (siehe `docs/images/mesh_watertight_iso.png`) weiterhin klar
   LKW-förmig und solide, keine sichtbaren Löcher mehr. Für einen tatsächlichen 3D-Druck
   ggf. zusätzlich in Blender/Meshmixer prüfen, ob die Mikro-Henkel optisch stören.
5. **Colab-Stabilität im Blick behalten.** Die Laufzeitumgebung setzt sich sehr häufig
   zurück (Abschnitt 2). Vor jeder längeren Arbeitssitzung zuerst prüfen, ob venv/Datensatz/
   Masken noch da sind, und im Zweifel zuerst den Cache aus `nerf_cache/` wiederherstellen
   (Masken/Ergebnisse in Sekunden statt in Minuten), statt sofort alles neu zu bauen.
6. **`pipeline_clean.ipynb` mit dem tatsächlichen Chat-Verlauf synchronisieren.** Die
   Notebook-Datei enthält nicht alle zuletzt verwendeten Codezellen (z. B. den
   Sparse-View-COLMAP-Test aus Abschnitt 4b und das Evaluierungsskript aus Abschnitt 5
   fehlen dort noch) — bei Gelegenheit als eigene Notebook-Abschnitte nachtragen, damit
   das Notebook allein zum Reproduzieren reicht.
7. **Schriftlichen Bericht verfassen.** ✅ `paper/main.pdf` (IEEE, 3 Seiten), enthält beide CAD-Vergleiche.
8. **Web-App Ende-zu-Ende auf Colab.** ✅ **Erledigt (2026-11-19).** Ritter und Strickfrosch hochgeladen → STL.
   Stolperstellen: Lädt die Browserseite während eines Jobs neu, bricht der Job ab. Die STL wird vor der Anzeige
   nach Drive kopiert und ist dort auch dann vorhanden, wenn die Seite danach ausfällt. Frosch, erste Aufnahme:
   COLMAP 8/25. Aus nächster Nähe aufgenommen, Boden unscharf, Strickmuster mehrdeutig. Zweite Aufnahme mit
   mehr Abstand: 23 Fotos → wasserdichte STL (`results/frog/`, ohne CAD).
9. **Offen:** Bodenschnitt beim Ritter prüfen (warum nicht gegriffen?). Dafür den Lauf mit `hull.py --variants`
   wiederholen und die Zeile `floor:` im Log lesen. Danach Sparse-View-Test auf eigenen Fotos (Ritter mit 10 / 14 /
   18 Fotos). Figur-STL auf mm skalieren, sobald die echte Höhe bekannt ist.
