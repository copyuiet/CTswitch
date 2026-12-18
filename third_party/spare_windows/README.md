# Windows 版 SPARE

在 D:\SRTP 根目录打开 PowerShell。可执行文件位于 `bin\spare\spare.exe`，同目录的两个 OpenMesh DLL 需要保留。此构建使用 VS Community 2017 15.9、MSVC 19.16、SDK 10.0.19041.0、CMake 3.12、x64 Release、OpenMP 2.0 和 Eigen 求解器。未启用 MKL。上游代码限研究用途，详见 [SPARE 说明](../spare/README.md)。

## 验证官方 test1

以下命令使用项目现有的 Python 和 NumPy。第一条命令只读核验首次结果。第二条命令从头运行，每次在 `build\demo` 下新建独立目录，保留日志、参数、PLY 和 verification.json。

```powershell
.\code\.venv\Scripts\python.exe -B -I .\third_party\spare_windows\test_demo.py --check-only
.\code\.venv\Scripts\python.exe -B -I .\third_party\spare_windows\test_demo.py
```

测试使用上游 `scripts/run_demo.sh` 的参数及 16 个 OpenMP 线程。首次结果在 `build\demo\fit_res.ply`。本机两次验证的三角面索引均与源网格一致，顶点数为 11,292，三角面数为 22,516。与目标同编号顶点的三维距离均方根由 0.248463 降至 0.012066，与仓库 `our_res.ply` 的最大单坐标绝对差约 1e-7。单位沿用样例。仅验证了官方 OBJ 输入及 PLY 输出，尚未验证患者网格。

如果直接调用程序，三个参数依次为源网格、目标网格、输出前缀。父目录需预先创建。使用新的前缀避免覆盖，程序会追加 `_res.ply` 和 `_params.txt`。上游在某些输入错误时仍会返回 0，务必检查输出文件及拓扑。

## 从已解压的源码重新编译

现有程序可直接使用。下列命令仅在需要重建时执行，会更新构建产物。每一步成功后再继续。

```powershell
$root = 'D:\SRTP'
$cm = 'D:\Visualstudio2017\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
Set-Location "$root\build\openmesh"
& $cm -G 'Visual Studio 15 2017 Win64' -T host=x64 -DBUILD_APPS=OFF -DOPENMESH_BUILD_SHARED=ON -DCMAKE_INSTALL_PREFIX=D:/SRTP/third_party/OpenMesh ../OpenMesh-8.1
& $cm --build . --config Release --target INSTALL -- /m:1
Set-Location "$root\build\spare"
& $cm -G 'Visual Studio 15 2017 Win64' -T host=x64 ../../third_party/spare_windows
& $cm --build . --config Release --target spare -- /m:1
Set-Location $root
```

[Windows 构建配置](CMakeLists.txt) 在 `build\spare\compat` 下生成两个 cpp 副本，将四处 OpenMP 循环计数器改成有符号 64 位类型，以适配 VS 2017。原始 SPARE 文件保持不变。编译日志在 `build\spare\build.log` 和 `build\openmesh\build.log`。上游有类型转换、printf 格式和网格测地线函数无兜底返回值等警告。后两处函数假设给定顶点属于指定三角面，处理新数据时应检查网格有效性。

## 下载记录

- [SPARE](https://github.com/yaoyx689/spare/tree/15eed7dd13d06239056504c9896f0d09165bba7f) 的源码及示例在 `third_party\spare`，NanoFlann 使用仓库自带头文件。
- [Eigen 3.4.0](https://gitlab.com/libeigen/eigen/-/releases/3.4.0) 解压在 `third_party\eigen-3.4.0`。
- [OpenMesh 8.1](https://www.graphics.rwth-aachen.de/software/openmesh/download/) 源码在 `build\OpenMesh-8.1`，本地安装路径为 `third_party\OpenMesh`。
- 保留的三个压缩包在 `build\downloads`。下表是本机下载后计算的 SHA-256。

| 文件 | SHA-256 |
|---|---|
| spare.zip | 932D7AFE050B130E0B6EA460D12B8A3CA353B4497F15F2877DCCF78796DD5348 |
| eigen-3.4.0.tar.gz | 8586084F71F9BDE545EE7FA6D00288B264A2B7AC3607B974E54D13E7162C1C72 |
| OpenMesh-8.1.zip | 75E46DDCCF20251733E57D4CC70F04387F70E3BD87B9A5FA8E0FD31C1EA67665 |
