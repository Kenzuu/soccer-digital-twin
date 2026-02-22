# ライセンス台帳

> 更新日: 2026-02-22
> すべての導入コンポーネントをここで管理する。

| コンポーネント | ライセンス | 種別 | 導入箇所 | 根拠URL | 削除手順 |
|-------------|---------|------|---------|---------|---------|
| PyTorch | BSD 3-Clause | 商用可 ✅ | src/ 全体 | https://github.com/pytorch/pytorch/blob/main/LICENSE | pip uninstall torch torchvision |
| OpenCV (opencv-python) | Apache 2.0 | 商用可 ✅ | src/ 全体 | https://github.com/opencv/opencv/blob/master/LICENSE | pip uninstall opencv-python |
| Kornia | Apache 2.0 | 商用可 ✅ | src/field_registration/ | https://github.com/kornia/kornia/blob/main/LICENSE | pip uninstall kornia |
| NumPy | BSD 3-Clause | 商用可 ✅ | src/ 全体 | https://numpy.org/doc/stable/license.html | pip uninstall numpy |
| SciPy | BSD 3-Clause | 商用可 ✅ | src/ 全体 | https://github.com/scipy/scipy/blob/main/LICENSE.txt | pip uninstall scipy |
| Hydra / OmegaConf | MIT | 商用可 ✅ | src/config.py | https://github.com/facebookresearch/hydra/blob/main/LICENSE | pip uninstall hydra-core omegaconf |
| ScaleLSD | MIT | 商用可 ✅ | src/field_registration/line_detector.py | https://github.com/ant-research/scalelsd | pip uninstall scalelsd |
| SupeRANSAC | MIT | 商用可 ✅ | src/field_registration/homography_estimator.py | https://github.com/danini/superansac | pip uninstall superansac |
| RF-DETR | Apache 2.0 | 商用可 ✅ | src/detection/player_detector.py | https://github.com/roboflow/rf-detr | pip uninstall rfdetr |
| ByteTrack | MIT | 商用可 ✅ | src/detection/tracker.py | https://github.com/ifzhang/ByteTrack | pip uninstall bytetrack |
| matplotlib | PSF License | 商用可 ✅ | src/visualization/ | https://matplotlib.org/stable/users/project/license.html | pip uninstall matplotlib |
