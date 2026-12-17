# 不带参数：用 Android 调试密钥（CN=Android Debug）签名，仅供本机 / 局域网内部测试安装。
# 正式发行：传 -Keystore 与 -KeyAlias（或设 ALBA_KEYSTORE / ALBA_KEY_ALIAS），口令放在 NSH_KEYSTORE_PASSWORD。
# 详见仓库 docs/MOBILE_RELEASE_SIGNING.md。
param(
    [string]$Keystore = $env:ALBA_KEYSTORE,
    [string]$KeyAlias = $env:ALBA_KEY_ALIAS,
    [ValidateSet('apk', 'aab')][string]$Format = 'apk',
    [string]$Out = '.nsh/out'
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..\..')
try {
    if (!$env:ANDROID_HOME) { $env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk" }
    if (!$env:JAVA_HOME) { $env:JAVA_HOME = "$env:ANDROID_HOME\jdk17" }
    $env:Path = "$env:JAVA_HOME\bin;$env:LOCALAPPDATA\nsh\bin;$env:Path"
    $classes = 'native/android/build/classes'
    $stubs = 'native/android/build/stubs'
    $android = "$env:ANDROID_HOME\platforms\android-35\android.jar"
    Remove-Item -Recurse -Force $classes, $stubs -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $classes, $stubs | Out-Null
    # NshView 只是编译期桩，运行时由 NSH 宿主 dex 提供，不打进 camera.jar
    javac --release 8 -encoding UTF-8 -classpath $android -d $stubs native/android/stubs/com/longbridge/nsh/NshView.java
    if ($LASTEXITCODE) { throw "javac stubs failed: $LASTEXITCODE" }
    javac --release 8 -encoding UTF-8 -classpath "$android;$stubs" -d $classes native/android/Capture.java native/android/PhotoOutput.java native/android/CameraRoute.java
    if ($LASTEXITCODE) { throw "javac failed: $LASTEXITCODE" }
    jar cf native/android/build/camera.jar -C $classes .
    if ($LASTEXITCODE) { throw "jar failed: $LASTEXITCODE" }
    $sign = @()
    if ($Keystore) {
        if (!$KeyAlias) { throw '使用发行 Keystore 时需要 -KeyAlias（或 ALBA_KEY_ALIAS）' }
        if (!$env:NSH_KEYSTORE_PASSWORD) { throw '请先设置 NSH_KEYSTORE_PASSWORD（发行 Keystore 口令）' }
        $sign = @('--keystore', $Keystore, '--key-alias', $KeyAlias)
        Write-Host "发行签名：$Keystore（别名 $KeyAlias）"
    } else {
        Write-Host '未提供发行 Keystore：使用 Android 调试密钥，产物仅供内部测试安装'
    }
    nsh package --target android --format $Format -o $Out @sign
    if ($LASTEXITCODE) { throw "nsh package failed: $LASTEXITCODE" }
} finally { Pop-Location }
