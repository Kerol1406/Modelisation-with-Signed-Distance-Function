SDF Morphing: Chat -> Éléphant

But: générer une animation mathématique (morphing) basée sur l'interpolation des Signed Distance Functions (SDF) de deux silhouettes.

Prérequis

- Python 3.8+
- Installer dépendances:

```powershell
pip install -r requirements.txt
```

Fichiers

- `sdf_morph.py`: script principal. Charge deux images (silhouettes), calcule les SDF, interpole, extrait contours et génère une vidéo.
- `requirements.txt`: dépendances Python.

Utilisation

```powershell
python sdf_morph.py --cat cat.png --elephant elephant.png --out morph.mp4 --frames 80 --size 512 512 --fps 24
```

Principes (bref)

- Une SDF associe à chaque point (pixel) la distance signée au contour: négative à l'intérieur, positive à l'extérieur, zéro sur le contour.
- Pour obtenir un morphing géométrique propre, on interpole linéairement les SDF: sdf_t = (1-t)*sdf_cat + t*sdf_elephant.
- Le contour intermédiaire (forme à instant t) est l'ensemble des points où sdf_t = 0 (la valeur nulle) — on trace ce niveau-0.

Notes et améliorations possibles

- Le script suppose que les silhouettes sont foncées sur fond clair. Ajuster `load_and_binarize` si besoin.
- Pour alléger et accélérer: utiliser numba, réduire la résolution, ou pré-calculer et réutiliser maps.
- Option avancée: interpolation non-linéaire (réglage d'easing), reparamétrisation pour correspondance de caractéristiques (oreilles, pattes). Cela requiert correspondance de points (ex: Thin-Plate Spline) et n'est pas dans ce script minimal.

Licence: libre pour usage éducatif.
