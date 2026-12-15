# Assets

Runtime assets are grouped by ownership:

- `objects/inhand_object/`: cube model, meshes, and textures used by reorientation tasks.
- `robots/gaiahand20_right/`: Gaia20 config, URDF, MJCF, and current CAD meshes.
- `robots/pantheon15q_hand/`: Pantheon15Q config, URDF, MJCF, and meshes.

Robot model files must reference only their local `meshes/` directory. Python configs expose lazy `EntityCfg` factories so importing the package does not compile MuJoCo models.
