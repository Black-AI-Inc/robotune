# Third-party notices

robotune is Copyright (c) 2026 Black AI Inc. and released under the MIT License (see LICENSE). The MIT license covers
Black AI Inc.'s own code and documentation only. The components below are not owned by Black AI Inc.
They are used under their own licenses, whose copyright notices must be kept with any copy or
binary distribution of robotune.

| Component | Where in robotune | License |
|---|---|---|
| R1-7A URDF and STL meshes (Unitree `r1-7a_sdk`) | `python/robotune/resources/robots/unitree_r1_7a/urdf/R1_Robotic_Arm.urdf`, `.../unitree_r1_7a/meshes/r1/`, and the kinematic/inertial data in `.../unitree_r1_7a/model.yaml` | BSD-3-Clause, HangZhou YuShu Technology Co., Ltd. (Unitree Robotics) |
| DEX1-1 URDF and STL meshes (Unitree `dex1_1_service`) | `python/robotune/resources/robots/unitree_r1_7a/urdf/dex1_1.urdf`, `.../unitree_r1_7a/meshes/dex1/` | BSD-3-Clause, HangZhou YuShu Technology Co., Ltd. (Unitree Robotics) |
| AgileX PiPER URDF, meshes, and CAN V2 protocol (`piper_ros`, `piper_sdk`) | `python/robotune/resources/robots/agilex_piper/`, `include/robotune/piper_can.h`, `src/piper_can.cpp` | MIT, RosenYin / Agilex Robotics Co., Ltd. |
| OpenArm v1.0 URDF, meshes, and CAN-FD parameters (`openarm_description`, `openarm_can`) | `python/robotune/resources/robots/openarm_v1/`, `src/mit_can.cpp` | Apache-2.0, Enactic, Inc. |
| I2RT YAM v1 URDF, meshes, and motor/gripper parameters (`i2rt`) | `python/robotune/resources/robots/i2rt_yam/` | MIT, I2RT Robotics |
| IM6014 protocol test vectors | `tests/cpp/test_core.cpp` (byte vectors generated with the `r1-7a_sdk` reference codec) | BSD-3-Clause, Unitree Robotics |
| unitree_sdk2 (statically linked when the DEX1 DDS backend is built) | `robotune/_core` extension, `src/dex1_dds.cpp` | BSD-3-Clause, Unitree Robotics |
| Eclipse Cyclone DDS (dynamically linked through unitree_sdk2) | runtime dependency | EPL-2.0 or EDL-1.0 |
| Eigen | headers compiled into the C++ core | MPL-2.0 |
| yaml-cpp | linked library | MIT |
| pybind11 | Python bindings | BSD-3-Clause |
| PySide6 / Qt 6 | debugger GUI, optional dependency, not bundled | LGPL-3.0 |
| pyqtgraph, PyVista, pyvistaqt | debugger GUI, optional dependencies, not bundled | MIT |
| VTK, NumPy | runtime Python dependencies, not bundled | BSD-3-Clause |
| PyYAML | runtime Python dependency, not bundled | MIT |

## Unitree r1-7a_sdk (R1-7A URDF, meshes, protocol test vectors)

```
BSD 3-Clause License

Copyright (c) 2026 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Unitree dex1_1_service (DEX1-1 URDF and meshes)

```
BSD 3-Clause License

Copyright (c) 2016-2025 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Unitree unitree_sdk2

```
BSD 3-Clause License

Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## AgileX PiPER (`piper_ros` & `piper_sdk`, URDF, meshes, CAN V2 protocol)

URDF kinematics, link meshes (`python/robotune/resources/robots/agilex_piper/`), and CAN V2 protocol specifications (`include/robotune/piper_can.h`, `src/piper_can.cpp`) are derived from `piper_ros` and `piper_sdk`.

```
MIT License

Copyright (c) 2024 RosenYin (piper_ros)
Copyright (c) 2024 Agilex Robotics Co., Ltd. (piper_sdk)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## OpenArm v1.0 (`openarm_description` & `openarm_can`, URDF, meshes, CAN-FD reference)

Robot description parameters, scaled meshes (`python/robotune/resources/robots/openarm_v1/`), and SocketCAN CAN-FD / Damiao motor constants are derived from Enactic's `openarm_description` and `openarm_can`.

```
Copyright 2025-2026 Enactic, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## I2RT YAM (`i2rt`, URDF, meshes, motor & gripper parameters)

YAM v1 URDF kinematics, `linear_4310` gripper model, STL meshes (`python/robotune/resources/robots/i2rt_yam/`), and Damiao motor parameters are derived from `i2rt`.

```
MIT License

Copyright (c) I2RT Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
