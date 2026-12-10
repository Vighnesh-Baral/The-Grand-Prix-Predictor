# Visual asset credits

## Supplied 3D car

- **F1 2026 concept (polygon model)** by Qvist_designs.
- Source: https://sketchfab.com/3d-models/f1-2026-concept-polygon-model-ea3bde709b1e4dc9b0ec8557d106ed42
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
- The model was supplied by the project owner as a GLB. The frontend applies a graphite PBR material because the supplied file does not define a base-colour material. Animated airflow and pressure-style overlays are illustrative and are not CFD simulation output.
- `frontend/public/models/f1-car-optimised.glb` is a modified version of that model (welded, simplified to about 280k triangles and meshopt-compressed with glTF-Transform) used by the Three.js landing scene. The original `f1-car.glb` is kept unchanged.
- `frontend/public/models/aero-streamlines.json` is generated from the model outline by `tools/bake_aero_streamlines.py`. Streamlines and the surface pressure map are illustrative explanations, not CFD solver output or measured data.

## Formula One photography

The frontend uses Wikimedia Commons thumbnail URLs. Images are served from Wikimedia's thumbnail host when the site is online; they are not redistributed as local image files in this archive. Every image also displays a source/licence link in the interface.

| Frontend use | Image / file | Creator / credit | Licence | Source |
|---|---|---|---|---|
| Race feature, qualifying, hero | `FIA F1 Austria 2023 Nr. 63 (1).jpg` | Lukas Raich | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:FIA_F1_Austria_2023_Nr._63_(1).jpg |
| Circuit overview, Brazil / Interlagos | `Grande Prêmio São Paulo de Fórmula 1 (52497080967).jpg` | Governo do Estado de São Paulo; photograph credited to Beto Issa / Fórmula 1 | CC BY 2.0 | https://commons.wikimedia.org/wiki/File:Grande_Pr%C3%AAmio_S%C3%A3o_Paulo_de_F%C3%B3rmula_1_(52497080967).jpg |
| Practice / pit operations | `Aston Martin pit USGP 2021.jpg` | Declan M Martin | Public domain | https://commons.wikimedia.org/wiki/File:Aston_Martin_pit_USGP_2021.jpg |
| Driver / on-track duel | `2012 Italian GP - Alonso-Vettel.jpg` | Francesco Crippa | CC BY 2.0 | https://commons.wikimedia.org/wiki/File:2012_Italian_GP_-_Alonso-Vettel.jpg |
| Race pack / weekend preview | `Formula one.jpg` | Rick Dikeman | CC BY-SA 3.0 (also published under GFDL) | https://commons.wikimedia.org/wiki/File:Formula_one.jpg |
| Constructor / car performance | `APEX_MOVIE_F1CAR.jpg` | Mac Edmunds | CC BY-SA 4.0 | https://commons.wikimedia.org/wiki/File:APEX_MOVIE_F1CAR.jpg |

The CC BY and CC BY-SA photographs require attribution and licence notices. CC BY-SA material is subject to its share-alike terms when adapted. Refer to each Commons file page for full attribution and licence details before republishing images outside this project.

## Country flags

Small flag images are loaded from FlagCDN (`https://flagcdn.com/`). They are presentation assets only; country codes are mapped from the dataset's country names and standard driver / constructor identifiers.

## Project notice

The Grand Prix Predictor is an independent motorsport analytics project and is not affiliated with Formula 1, the FIA, or any Formula One team. Formula One and team names are used descriptively.
