# Gruppe 7 — Objektrekonstruktion (Neural Rendering, VLM)

Kursprojekt, FH Technikum Wien. Ziel: aus 5–30 Fotos eines Objekts automatisch ein
3D-Modell (STL) rekonstruieren — mit 3D Gaussian Splatting (nerfstudio/splatfacto) und
sprachgesteuerter Segmentierung (Grounding DINO + SAM2), damit nur das benannte Objekt
(z. B. "the toy truck") im Mesh landet, nicht der Hintergrund.

Vollständiger Projektstatus, Architektur, Testergebnisse und offene Punkte:
siehe **[PROJECT_STATUS.md](PROJECT_STATUS.md)**.

## Anforderungs-Checkliste

Abgleich mit den Punkten der Aufgabenstellung — was umgesetzt ist und wo genau:

| # | Anforderung | Status | Umsetzung |
|---|---|---|---|
| 1 | 3D-Rekonstruktion aus Fotos | ✅ fertig | `ns-train splatfacto` (3D Gaussian Splatting), [`pipeline_clean.ipynb`](pipeline_clean.ipynb) Abschnitt 5 · Details: [PROJECT_STATUS.md §1](PROJECT_STATUS.md#1-status-nach-punkten-der-aufgabenstellung), [§3](PROJECT_STATUS.md#3-was-technisch-umgesetzt-wurde) |
| 2 | Sprachgesteuerte Segmentierung (Text → nur das genannte Objekt) | ✅ fertig | Grounding DINO + **SAM2**, 251/251 Masken erzeugt, [`pipeline_clean.ipynb`](pipeline_clean.ipynb) Abschnitt 4 |
| 3 | Masken vor/während dem Training angewendet (Hintergrund wird nie trainiert) | ✅ fertig | `ns-train ... --masks-path masks`, [`pipeline_clean.ipynb`](pipeline_clean.ipynb) Abschnitt 5 |
| 4 | Export als STL | ✅ fertig | Gaussians → Poisson-Mesh → STL, [`pipeline_clean.ipynb`](pipeline_clean.ipynb) Abschnitt 8 · Ergebnis: [`truck_object_30k.stl`](results/truck/truck_object_30k.stl) |
| 5 | (optional, ~10 %) Evaluierung vs. CAD-Referenz (Chamfer-Distanz) | ✅ fertig | Zwei gedruckte Objekte gegen ihre Original-STL, gleiche Parameter: Drache **1,01 mm**, Ritter **1,76 mm** — beide ≈ 1,1 % der Objektdiagonale. Siehe [Evaluierung](#evaluierung), Skript [`eval/chamfer_eval.py`](eval/chamfer_eval.py) |
| — | Zielszenario: eigene Fotos eines echten Objekts | ✅ fertig (STL) | Figur (43 Fotos), Drache (21), Ritter (18), Strickfrosch (23) — siehe [Eigene Fotos](#eigene-fotos-3d-gedruckte-figur) und [Web-App](#web-app-fotos-hochladen--stl) |
| — | Wenige Fotos (5–30) | ✅ fertig | Eigene Aufnahmen mit 18 und 21 Fotos im CAD-Vergleich; kontrollierter Sparse-View-Test auf truck-Teilmengen (n=12/20/24/30), siehe [PROJECT_STATUS.md §4](PROJECT_STATUS.md#4-sparse-view-test-funktioniert-die-pipeline-mit-530-fotos) |
| — | Bedienbar ohne Code | ✅ fertig | Web-App auf Colab, Ende-zu-Ende getestet (Ritter, Frosch): Fotos + Beschreibung hochladen → STL |
| — | STL druckbar (watertight) | ✅ fertig | `truck_object_30k.stl` lokal mit `pymeshfix` repariert → [`truck_object_30k_watertight.stl`](results/truck/truck_object_30k_watertight.stl), siehe [PROJECT_STATUS.md §8](PROJECT_STATUS.md#8-was-noch-zu-tun-bzw-zu-prüfen-ist), Punkt 4 |

Methodenvorgabe eingehalten: ausschließlich 3D Gaussian Splatting, kein NeRF, kein
Methodenvergleich.

## Ergebnis (Visualisierung)

| Isometrisch | Draufsicht | Watertight-Version |
|---|---|---|
| ![Mesh, isometrische Ansicht](docs/images/mesh_iso.png) | ![Mesh, Draufsicht](docs/images/mesh_top.png) | ![Watertight-Mesh, isometrisch](docs/images/mesh_watertight_iso.png) |

Erste beide gerendert aus [`truck_object_30k.stl`](results/truck/truck_object_30k.stl) (342 342 Dreiecke,
30 000 Trainingsiterationen, nach Hintergrund-Maskierung + DBSCAN-Ausreißerfilterung).
Dritte Ansicht aus der lokal mit `pymeshfix` reparierten, **druckbaren (watertight)**
Version [`truck_object_30k_watertight.stl`](results/truck/truck_object_30k_watertight.stl)
(560 156 Dreiecke).

> **Fehlt noch:** ein Vorher/Nachher-Vergleich mit 1–2 Original-Fotos aus dem
> `truck`-Datensatz und der zugehörigen SAM2-Segmentierungsmaske. Diese liegen nur auf
> Colab/Google Drive (`/content/tandt/truck/images`, `/content/tandt/truck/masks`) — hier
> lokal nicht vorhanden. Zum Ergänzen: aus Colab je ein Originalbild und die passende
> `masks/<gleicher-name>.png`-Datei herunterladen und unter `docs/images/` ablegen
> (z. B. `photo_original.jpg`, `photo_mask.png`), dann sage Bescheid — ich baue sie ins
> README ein.

## Evaluierung

### CAD-Vergleich: 3D-gedruckter Drachen-Seitenhalter (Chamfer-Distanz)

Echte Evaluierung gegen ein **externes CAD-Modell**, wie in der Aufgabenstellung gefordert: ein selbst gedruckter
„Dragon Page Holder“ (MakerWorld, schwarze Platte + goldener Drache, 78 × 45 × 19 mm), **21 eigene Smartphone-Fotos**
(innerhalb der geforderten 5–30) auf gesprenkeltem Boden, durch die Web-App rekonstruiert.
Vergleich gegen die Original-Druckdatei mit [`eval/chamfer_eval.py`](eval/chamfer_eval.py).

![Original, Rekonstruktion und Abweichung](docs/images/dragon_eval.png)

Vergleich mit dem **ganzen Objekt** (Platte + Drache):

| Version | Was sich geändert hat | Chamfer | F-Score @1 / 2 / 5 mm |
|---|---|---|---|
| v1 | Prompt „a black and gold dragon page holder“ → Maske nur auf dem goldenen Drachen; Mesh nur aus Silhouetten | 2,79 mm | 0,28 / 0,49 / 0,88 |
| v3 | Prompt „a gold dragon. a black plate“ (zwei Teile → beide maskiert) + Tiefe aus 3DGS | 2,24 mm | 0,37 / 0,60 / 0,89 |
| **v4** | + **Bodenebene** abgeschnitten (alles darunter war ungesehenes Volumen) | **1,01 mm** (1,1 % der Diagonale) | **0,69 / 0,84 / 0,99** |

v4 im Detail: Genauigkeit (Rek. → CAD) 1,12 mm (Median 0,62), Vollständigkeit (CAD → Rek.) 0,90 mm (Median 0,49).
Ergebnis: [`results/dragon/dragon_v4_object.stl`](results/dragon/dragon_v4_object.stl) (wasserdicht, 668 k Dreiecke).

**Was das heißt:** Platte mit Daumenloch, Dicke und Drache (Kopf, Körper, eingerollter Schwanz) werden auf ~1 mm
genau getroffen; 99 % der Oberfläche liegen innerhalb von 5 mm. Größte Abweichungen: **Dellen in der glatten
schwarzen Plattenoberfläche** (ohne Textur ist die 3DGS-Tiefe dort verrauscht) und feine Details (Hörner, Schuppen).

**Einschränkungen, ehrlich benannt:**
- Die Parameter der Tiefen-Carving-Stufe (Anteil 0,8 der Ansichten, Toleranz 6 Voxel) wurden **auf genau diesem
  Objekt** aus 4 Varianten ausgewählt. Der Ritter (nächster Abschnitt) prüft sie an einem unabhängigen Objekt.
- Der **Maßstab ist angepasst** (COLMAP kennt keine absolute Größe): Ausrichtung per Ähnlichkeitstransformation
  (24 Hauptachsen-Starts + 48 zufällige + symmetrisches ICP mit Skalierung). Bewertet wird die **Form**, nicht die
  absolute Größe. Selbsttest (CAD gegen zufällig gedrehte/skalierte Kopie von sich selbst): 0,14 mm.
- Der Druck ist laut Nutzerin leicht anders skaliert als die Datei und hat Beschriftungen — beides wird durch die
  Skalierung bzw. als kleine Restabweichung aufgefangen.

### Zweites Objekt: gedruckter Ritter (Parameter unverändert)

Prüft, ob die am Drachen gewählten Parameter übertragbar sind. Kniender Ritter mit Umhang, goldenes PLA,
98 × 93 × 94 mm, eine Komponente; **18 Fotos** von schräg oben auf gesprenkeltem Boden, Prompt
„a golden figurine of a warior“. Rekonstruiert über die Web-App, **ohne jede Parameteränderung**.

![Ritter: CAD, Rekonstruktion, Abweichung](docs/images/warrior_eval.png)

| Objekt | Fotos | Diagonale | Chamfer | Chamfer / Diagonale | Median-Abweichung | F-Score @1 / 2 / 5 mm |
|---|---|---|---|---|---|---|
| Drache (v4) | 21 | 92 mm | 1,01 mm | 1,10 % | 0,54 mm | 0,69 / 0,84 / 0,99 |
| **Ritter** | 18 | 165 mm | **1,76 mm** | **1,07 %** | 1,12 mm | 0,45 / 0,72 / 0,94 |

Relativ zur Objektgröße ist der Fehler gleich. Die Parameter sind also nicht auf den Drachen überangepasst.
In Millimetern ist er größer, weil der Ritter fast doppelt so groß und geometrisch deutlich komplexer ist.

![Verteilung der Abweichungen](docs/images/deviation_violin.png)

Verteilung aller Punkt-zu-Fläche-Abstände in beide Richtungen (Linie = Median, gestrichelt = Mittelwert = Chamfer;
Werte über der Achsengrenze sind abgeschnitten, < 1,5 % der Punkte). Links in mm, rechts normiert auf die Diagonale:
normiert sind die beiden Verteilungen fast deckungsgleich.

Woher die Abweichungen beim Ritter kommen (gelb im Bild):
- **Unter der Standfläche:** ein bis zu 15 mm tiefer Wulst unter Knie und Umhang, 7 % der Oberfläche. Der
  Bodenschnitt hat hier offenbar nicht gegriffen; das Log des Laufs ist nicht erhalten, daher ungeklärt.
- **Verdeckte Konkavitäten:** Innenseite des Umhangs, Raum zwischen Armen und Rumpf. Alle Fotos stammen aus einer
  Höhe von schräg oben, keine Ansicht sieht hinein; Silhouetten können sie nicht aushöhlen.
- **Feindetails** (Nieten, Visier, Umhangsaum) liegen unter der Voxelauflösung.

### Selbstkonsistenz-Proxy (truck)

Die Aufgabenstellung sieht optional (~10 % der Bewertung) einen Vergleich der
rekonstruierten STL-Geometrie mit einem **externen CAD-Referenzmodell** (Chamfer-Distanz)
vor. Bis zum Figur-Lauf war kein passendes physisches Objekt mit auffindbarem CAD-Modell verfügbar.

**Stattdessen umgesetzt: Selbstkonsistenz-Test (Proxy, kein CAD-Vergleich).** Die volle
251-Foto-Rekonstruktion dient als Pseudo-Referenz; eine Sparse-Rekonstruktion aus 30
Fotos (22 registrierte Bilder) wird nach Ausrichtung (Normalisierung + Rotationssuche +
ICP) dagegen verglichen. Ergebnis: ICP-Inlier-RMSE 0,0263, bidirektionale
Chamfer-Distanz 0,2497 (beide auf Objektgröße normiert) — Grundform stimmt überein, aber
ein spürbarer Teil der Sparse-Geometrie weicht von der Referenz ab.

**Wichtig:** Das ist ausdrücklich **kein** Vergleich mit einem externen CAD-Modell, wie
im Aufgabentext gefordert, sondern ein selbst gewählter Ersatz-Ansatz, weil kein
Referenzobjekt verfügbar war. Diese Einschränkung sollte im Bericht/bei der Abgabe klar
benannt werden, statt die Proxy-Metrik als die geforderte CAD-Auswertung darzustellen.
Volle Methodik: [PROJECT_STATUS.md §5](PROJECT_STATUS.md#5-evaluierung-chamfer-distanz).

## Eigene Fotos: 3D-gedruckte Figur

Erster Lauf der Pipeline auf **selbst aufgenommenen Fotos** (2026-10-25) — genau das Szenario der Aufgabenstellung:
eine 3D-gedruckte Figur (schwarzes PLA), **43 Smartphone-Fotos** (iPhone, 4032×3024, für COLMAP auf 1200×1600
verkleinert), Rundgang um die stehende Figur auf drei Höhen, gesprenkelter Boden als Textur. Textprompt: `"a figurine."`

| Schritt | Ergebnis |
|---|---|
| COLMAP (Kameraposen) | **43/43 Bilder registriert** ("COLMAP found poses for all images") — zum Vergleich: truck-Teilmengen 73–75 %, ABO-Drehteller 2/72 |
| Grounding DINO + SAM2 (Masken) | **43/43**, 0 Bilder ohne Box, visuell sauber (keine abgeschnittenen Gliedmaßen) |
| splatfacto-Training (7000 Iter., Masken) | fertig, 125 573 Gaussians |
| Mesh ohne Carving (wie bei truck: DBSCAN) | ❌ Figur in einer Wolke aus Hintergrund-Gaussians, Bounding Box 3,1 × 3,0 × 2,1 |
| **Mesh mit Masken-Carving** | ✅ **31 038 Gaussians → STL mit 199 253 Dreiecken**, Bounding Box 0,83 × 0,63 × 0,84; Figur klar erkennbar (Schulterpanzer, Rucksack, Arme, Beine); Beine dünner/lückenhafter als der Torso; Unterseite offen |

**Neuer Pipeline-Schritt: Masken-Carving (Visual Hull).** splatfacto initialisiert die Gaussians aus der
COLMAP-Punktwolke des *ganzen Raums*. Die Masken verhindern nur, dass Hintergrund-Gaussians trainiert werden — gelöscht
werden sie nicht. Beim truck trennte DBSCAN sie ab, bei der Figur waren Boden und Figur zu einem Cluster verwachsen.
Lösung: jedes Gaussian-Zentrum in alle 43 Kameras projizieren und nur behalten, wenn es in ≥ 90 % der Ansichten
innerhalb der SAM2-Maske liegt. Damit werden die Masken nicht nur beim Training, sondern auch beim Mesh-Export
genutzt. Details: [`notebooks/photos_to_stl.ipynb`](notebooks/photos_to_stl.ipynb), Abschnitt 7.

Bewährte Aufnahmeregeln (stehen auch im Notebook): Objekt bleibt stehen, man geht selbst herum; 2–3 Runden auf
verschiedenen Höhen; texturierter Untergrund; gleichmäßiges Licht, kein Blitz, kein Zoom; Fotos als Original-Datei
übertragen (Messenger komprimieren sonst auf ~1 MP und entfernen EXIF).

Da die Figur 3D-gedruckt ist, existiert ihr Druck-STL — damit ist eine **echte CAD-Evaluierung** (Chamfer-Distanz
gegen die Original-Druckdatei) möglich, sobald diese Datei vorliegt.

## Web-App: Fotos hochladen → STL

[`app/`](app/) macht die Pipeline als Webseite nutzbar (Gradio): 20–30 Fotos hochladen, kurz beschreiben, was zu
sehen ist („a figurine“), nach ~30 min 3D-Vorschau im Browser + STL-Download.

**Starten:** in Google Colab (T4-GPU) den Inhalt von [`app/colab_start.py`](app/colab_start.py) in **eine** Zelle
kopieren und ausführen (oder [`notebooks/web_app.ipynb`](notebooks/web_app.ipynb) öffnen). Die Zelle baut die
Umgebung, holt den Code aus diesem Repository und gibt einen öffentlichen Link `https://….gradio.live` aus.

| Datei | Inhalt |
|---|---|
| [`app/app.py`](app/app.py) | Oberfläche + Ablauf mit Fortschrittsanzeige und Plausibilitätsprüfungen (genug Fotos, COLMAP-Registrierung ≥ 60 %, Objekt auf ≥ 70 % der Fotos gefunden) |
| [`app/style.py`](app/style.py) | Design: gebrochenes Weiß, Weiß, Dunkelgrau, Hellblau, Akzente in Bordeaux und Smaragd — plus ein paar versteckte ♉-Details |
| [`app/pipeline.py`](app/pipeline.py) | Pipeline-Schritte: Fotos vorbereiten (EXIF, HEIC), COLMAP, Grounding DINO + SAM2, splatfacto |
| [`app/hull.py`](app/hull.py) | Mesh aus trainierter Szene + Masken (GPU-Voxelgitter 288³): Silhouetten → Bodenebene abschneiden → Tiefe aus 3DGS (freier Raum) → Marching Cubes → wasserdichte STL |

### Test mit einem weichen Objekt: Strickfrosch

Ein Objekt, für das die Pipeline nicht gebaut wurde: gestrickte Figur, flauschige Oberfläche, sich wiederholendes
Streifenmuster, kein CAD-Modell. Die Beschreibung nennt Farben und Kleidung („a green frog, orange jumpsuit, red and
white …“).

- **Erste Aufnahme scheitert:** nur 8 von 25 Fotos zugeordnet. Aus nächster Nähe aufgenommen, die Figur füllt das
  Bild, der Boden ist durch die geringe Schärfentiefe unscharf. SIFT findet am Boden keine Anker, und das
  Strickmuster liefert mehrdeutige Treffer. Dazu kommen große Sprünge in Höhe und Abstand zwischen den Fotos.
- **Zweite Aufnahme gelingt:** 23 Fotos aus mehr Abstand, scharfer Boden im Bild. Ergebnis
  [`results/frog/frog_object.stl`](results/frog/frog_object.stl): eine wasserdichte Komponente, 955 k Dreiecke. Kopf,
  Rumpf, Arme und beide Beine getrennt erkennbar. Fransige Wolle und dünne Bänder werden zu Rauschen bzw. gehen
  verloren.

![Frosch-Mesh aus drei Richtungen](docs/images/frog_mesh.png)

Folgerung für die Aufnahme: Der Abstand ist wichtiger als die Bildfüllung. Das Objekt sollte etwa ein Drittel des
Bildes einnehmen, der Rest soll scharfer, texturierter Untergrund sein.

## Repository-Struktur

| Pfad | Inhalt |
|---|---|
| [`app/`](app/), [`notebooks/web_app.ipynb`](notebooks/web_app.ipynb) | **Web-App** (siehe oben) |
| [`notebooks/photos_to_stl.ipynb`](notebooks/photos_to_stl.ipynb) | **Saubere, allgemeine Pipeline:** eigene Fotos + Textprompt → STL. Für ein neues Objekt nur Fotoordner und Prompt ändern |
| [`pipeline_clean.ipynb`](pipeline_clean.ipynb) | Vollständiges Arbeits-/Experimentprotokoll mit Zellausgaben: truck (Abschnitte 1–8), Sparse-View-Tests, Chamfer-Evaluierung, ABO-Test (Abschnitt 9), erster Figur-Lauf (letzte Zellen) |
| [`notebooks/archive/pipeline_v1.ipynb`](notebooks/archive/pipeline_v1.ipynb) | Erste Notebook-Version (SAM v1), nur historisch |
| [`results/truck/`](results/truck/) | truck-Ergebnis: [`truck_object_30k.stl`](results/truck/truck_object_30k.stl) (nicht watertight), [`truck_object_30k_watertight.stl`](results/truck/truck_object_30k_watertight.stl) (mit `pymeshfix` repariert, druckbar), `truck_positions.json` (Hilfsdaten für den 3D-Viewer) |
| [`results/figurine/`](results/figurine/) | Figur aus eigenen Fotos: [`figurine_object_carved.stl`](results/figurine/figurine_object_carved.stl) (Gaussian-Carving + Poisson; Torso gut, Beine lückenhaft) |
| [`results/dragon/`](results/dragon/) | Drachen-Halter aus 21 eigenen Fotos: aktuelle Version [`dragon_v4_object.stl`](results/dragon/dragon_v4_object.stl), frühere Versionen (v1 `dragon_object.stl`, v2) + Metriken des CAD-Vergleichs (`eval_*_metrics.json`) |
| [`results/warrior/`](results/warrior/) | Ritter aus 18 eigenen Fotos: [`warrior_object.stl`](results/warrior/warrior_object.stl) + Metriken `eval_warrior_metrics.json` |
| [`results/frog/`](results/frog/) | Strickfrosch aus 23 eigenen Fotos (kein CAD): [`frog_object.stl`](results/frog/frog_object.stl) |
| [`eval/`](eval/) | [`chamfer_eval.py`](eval/chamfer_eval.py): Ausrichtung (Ähnlichkeitstransformation + symmetrisches ICP) und Chamfer/F-Score gegen eine CAD-Referenz |
| [`results/abo_chair/`](results/abo_chair/) | ABO-Sessel (dense / N=30) — **geometrisch unbrauchbar**, siehe [PROJECT_STATUS.md §8](PROJECT_STATUS.md#8-was-noch-zu-tun-bzw-zu-prüfen-ist) |
| [`docs/images/`](docs/images/) | Renderings für dieses README |
| [`paper/`](paper/) | Wissenschaftliche Ausarbeitung (IEEE-Template) |
| [`PROJECT_STATUS.md`](PROJECT_STATUS.md) | Ausführliches Übergabedokument: Status, Umgebung, Ergebnisse, Evaluierung, bekannte Probleme |

Eingabefotos werden nicht ins Repository eingecheckt (Größe; liegen auf Google Drive).

## Ausführen

Auf **Google Colab** mit GPU (T4):

1. [`notebooks/photos_to_stl.ipynb`](notebooks/photos_to_stl.ipynb) in Colab öffnen (VS-Code-Colab-Erweiterung oder
   [colab.research.google.com](https://colab.research.google.com)), Laufzeit mit T4 verbinden.
2. Fotos als Ordner auf Google Drive legen; in Abschnitt 3 `DRIVE_PHOTOS` und `OBJECT_PROMPT` anpassen.
3. Zellen der Reihe nach ausführen (Umgebung ~30 min beim ersten Mal, COLMAP ~15 min, Masken ~1 min, Training ~10 min).

Details zur Umgebung (venv-Aufbau, Abhängigkeiten, bekannte Stolpersteine): [PROJECT_STATUS.md](PROJECT_STATUS.md), Abschnitt 2.
