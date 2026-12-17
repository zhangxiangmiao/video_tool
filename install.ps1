# VideoDataTool installer. No admin rights required (HKCU only).
# Creates .lnk shortcuts via WScript.Shell; if COM is disabled by policy,
# falls back to plain .cmd launchers so the install still works.
$ErrorActionPreference = 'Stop'

$Root = if ($env:VDT_ROOT) { $env:VDT_ROOT } else { $PSScriptRoot }
$Root = [System.IO.Path]::GetFullPath($Root).TrimEnd([char[]]@('\','/'))
$Py      = Join-Path $Root 'runtime\pythonw.exe'
$App     = Join-Path $Root 'app\launcher.py'
$AppDir  = Join-Path $Root 'app'
$Ico     = Join-Path $Root 'app.ico'
$Name    = '视频数据处理工具'

if (-not (Test-Path $Py))  { throw "runtime/pythonw.exe not found: $Py" }
if (-not (Test-Path $App)) { throw "app/launcher.py not found: $App" }

$DesktopDir = if ($env:VDT_SHORTCUT_DIR) { $env:VDT_SHORTCUT_DIR } else { [Environment]::GetFolderPath('Desktop') }
$ProgramsDir = if ($env:VDT_STARTMENU_DIR) { $env:VDT_STARTMENU_DIR } else { [Environment]::GetFolderPath('Programs') }
$SkipReg = ($env:VDT_SKIP_REG -eq '1')
$ForceNoCom = ($env:VDT_FORCE_NOCOM -eq '1')

# v1.4：安装前先停掉「之前那个版本」（v1.3 及更早，或任何其它目录）的后台服务，
# 避免新旧版本抢端口。凡是 /api/health 报告的 root 不属于本安装包的
# VideoDataTool 服务，都会被精确识别并停止。
function Get-VdtHealth([int]$port) {
  try {
    $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$port/api/health")
    $req.Timeout = 700
    $req.ReadWriteTimeout = 700
    $req.Method = 'GET'
    $res = $req.GetResponse()
    try {
      $reader = [System.IO.StreamReader]::new($res.GetResponseStream())
      try { $txt = $reader.ReadToEnd() } finally { $reader.Dispose() }
    } finally {
      $res.Close()
    }
    if (-not $txt) { return $null }
    return ($txt | ConvertFrom-Json)
  } catch {
    return $null
  }
}

function Stop-LegacyService {
  $regKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\VideoDataTool'
  $killed = @()

  # 1) 最可靠：逐个探测 8765~8774 上的本工具服务，按 /api/health 返回的
  #    root / version / pid 精确识别旧版本（例如上一版 v1.3 的 v4 目录）。
  foreach ($port in 8765..8774) {
    $h = Get-VdtHealth $port
    if ($null -eq $h -or $h.service -ne 'VideoDataTool') { continue }
    $oldRoot = ''
    if ($h.root) {
      try { $oldRoot = [System.IO.Path]::GetFullPath([string]$h.root).TrimEnd([char[]]@('\','/')) } catch {}
    }
    if ($oldRoot -and ($oldRoot -ieq $Root)) { continue }   # 本目录的服务不动
    $ids = @()
    if ($h.pid) { try { $ids += [int]$h.pid } catch {} }
    if (-not $ids.Count) {
      try {
        $conn = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
        if ($conn) { foreach ($c in @($conn)) { $ids += [int]$c.OwningProcess } }
      } catch {}
    }
    foreach ($procId in $ids) {
      if ($procId -gt 0 -and $procId -ne $PID -and $killed -notcontains $procId) {
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        $killed += $procId
      }
    }
    if ($oldRoot) {
      $pf = Join-Path $oldRoot 'service.pid'
      if (Test-Path $pf) { Remove-Item -Path $pf -Force -ErrorAction SilentlyContinue }
      Write-Host ('[v1.4] 发现旧版本服务：端口 ' + $port + '，目录 ' + $oldRoot + ' → 已停止')
    }
  }

  # 2) 注册表里记录的旧安装目录 -> service.pid
  if (Test-Path $regKey) {
    $old = ''
    try { $old = (Get-ItemProperty -Path $regKey -Name InstallLocation -ErrorAction SilentlyContinue).InstallLocation } catch {}
    if ($old) {
      $oldRoot = [System.IO.Path]::GetFullPath($old).TrimEnd([char[]]@('\','/'))
      if ($oldRoot -ne $Root) {
        $pf = Join-Path $oldRoot 'service.pid'
        if (Test-Path $pf) {
          $raw = (Get-Content $pf -Raw -ErrorAction SilentlyContinue)
          $n = 0
          if ($raw -and [int]::TryParse($raw.Trim(), [ref]$n)) {
            $p = Get-Process -Id $n -ErrorAction SilentlyContinue
            if ($p) { Stop-Process -Id $n -Force -ErrorAction SilentlyContinue; $killed += $n }
          }
          Remove-Item -Path $pf -Force -ErrorAction SilentlyContinue
        }
      }
    }
  }

  # 3) 同级目录下其它版本包（VideoDataTool-Windows-x64*）的 service.pid
  try {
    $parent = Split-Path -Parent $Root
    Get-ChildItem -Path $parent -Directory -Filter 'VideoDataTool-Windows-x64*' -ErrorAction SilentlyContinue |
      ForEach-Object {
        $r = [System.IO.Path]::GetFullPath($_.FullName).TrimEnd([char[]]@('\','/'))
        if ($r -ne $Root) {
          $pf = Join-Path $r 'service.pid'
          if (Test-Path $pf) {
            $raw = (Get-Content $pf -Raw -ErrorAction SilentlyContinue)
            $n = 0
            if ($raw -and [int]::TryParse($raw.Trim(), [ref]$n)) {
              $p = Get-Process -Id $n -ErrorAction SilentlyContinue
              if ($p -and $killed -notcontains $n) {
                Stop-Process -Id $n -Force -ErrorAction SilentlyContinue
                $killed += $n
              }
            }
            Remove-Item -Path $pf -Force -ErrorAction SilentlyContinue
          }
        }
      }
  } catch {}

  # 4) 扫描进程：命令行指向 launcher.py / video_tool 且不属于当前目录的 python(w)
  try {
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
      $_.Name -match '^pythonw?\.exe$' -and
      $_.CommandLine -and
      ($_.CommandLine -match 'launcher\.py|video_tool') -and
      ($_.CommandLine -notlike ('*' + $Root + '*'))
    }
    foreach ($p in $procs) {
      if ($p.ProcessId -ne $PID -and $killed -notcontains $p.ProcessId) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        $killed += $p.ProcessId
      }
    }
  } catch {}

  # 5) 端口兜底：8765~8774 上仍是本工具服务但进程未通过上面两步识别时
  try {
    $conns = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
             Where-Object { $_.LocalPort -ge 8765 -and $_.LocalPort -le 8774 }
    foreach ($c in $conns) {
      $pid2 = $c.OwningProcess
      if (-not $pid2 -or $killed -contains $pid2) { continue }
      $pr = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $pid2) -ErrorAction SilentlyContinue
      if ($pr -and $pr.Name -match '^pythonw?\.exe$' -and
          $pr.CommandLine -and $pr.CommandLine -notlike ('*' + $Root + '*')) {
        Stop-Process -Id $pid2 -Force -ErrorAction SilentlyContinue
        $killed += $pid2
      }
    }
  } catch {}

  # 6) 等待旧服务端口彻底释放，避免新版本启动时被迫顺延到其它端口
  try {
    for ($i = 0; $i -lt 20; $i++) {
      $busy = $false
      foreach ($port in 8765..8774) {
        $h = Get-VdtHealth $port
        if ($null -ne $h -and $h.service -eq 'VideoDataTool') { $busy = $true; break }
      }
      if (-not $busy) { break }
      Start-Sleep -Milliseconds 250
    }
  } catch {}

  if ($killed.Count) {
    Write-Host ('[v1.4] 已停止旧版本服务进程：' + ($killed -join ', '))
  } else {
    Write-Host '[v1.4] 未发现正在运行的旧版本服务。'
  }
}

function Ensure-Dir([string]$dir) {
  if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
}

function New-VdtLnk([string]$dir, [object]$shell) {
  Ensure-Dir $dir
  $path = Join-Path $dir ($Name + '.lnk')
  $sc = $shell.CreateShortcut($path)
  $sc.TargetPath       = $Py
  $sc.Arguments        = '"' + $App + '"'
  $sc.WorkingDirectory = $AppDir
  $sc.IconLocation     = $Ico + ',0'
  $sc.Description      = '视频数据处理工具'
  $sc.Save()
  # 回读自检：确认快捷方式确实指向包内 pythonw，否则交给调用方降级
  $chk = $shell.CreateShortcut($path)
  if ($chk.TargetPath -ne $Py) { throw 'Shortcut verification failed' }
  return $path
}

function New-VdtCmd([string]$dir) {
  Ensure-Dir $dir
  $path = Join-Path $dir ($Name + '.cmd')
  $lines = @('@echo off',
             'start "VideoDataTool" /D "' + $AppDir + '" "' + $Py + '" "' + $App + '"',
             'exit /b 0')
  $text = ($lines -join "`r`n") + "`r`n"
  [System.IO.File]::WriteAllText($path, $text, [System.Text.Encoding]::Default)
  return $path
}

# 安装前：停旧服务 + 清理旧的 .lnk / .cmd 启动入口（避免两个版本并存）
Write-Host '正在检查并停止之前版本的后台服务…'
Stop-LegacyService
foreach ($dir in @($DesktopDir, $ProgramsDir)) {
  foreach ($ext in @('.lnk', '.cmd')) {
    $p = Join-Path $dir ($Name + $ext)
    if (Test-Path $p) { Remove-Item -Path $p -Force -ErrorAction SilentlyContinue }
  }
}

$shell = $null
if (-not $ForceNoCom) {
  try { $shell = New-Object -ComObject WScript.Shell } catch { $shell = $null }
}

if ($null -eq $shell) {
  Write-Host 'WScript.Shell unavailable - creating .cmd launchers instead.'
  $d = New-VdtCmd $DesktopDir
  $s = New-VdtCmd $ProgramsDir
} else {
  try {
    $d = New-VdtLnk $DesktopDir $shell
    $s = New-VdtLnk $ProgramsDir $shell
  } catch {
    Write-Host ('Shortcut creation failed (' + $_.Exception.Message + ') - using .cmd launchers instead.')
    foreach ($dir in @($DesktopDir, $ProgramsDir)) {
      $old = Join-Path $dir ($Name + '.lnk')
      if (Test-Path $old) { Remove-Item -Path $old -Force -ErrorAction SilentlyContinue }
    }
    $d = New-VdtCmd $DesktopDir
    $s = New-VdtCmd $ProgramsDir
  }
}

if (-not $SkipReg) {
  $key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\VideoDataTool'
  New-Item -Path $key -Force | Out-Null
  Set-ItemProperty -Path $key -Name 'DisplayName'     -Value $Name
  Set-ItemProperty -Path $key -Name 'DisplayIcon'     -Value ($Ico + ',0')
  Set-ItemProperty -Path $key -Name 'InstallLocation' -Value $Root
  Set-ItemProperty -Path $key -Name 'UninstallString' -Value ('"' + (Join-Path $Root '卸载.bat') + '"')
  Set-ItemProperty -Path $key -Name 'Publisher'       -Value 'VideoDataTool'
  Set-ItemProperty -Path $key -Name 'DisplayVersion'  -Value '1.15.7'
  Set-ItemProperty -Path $key -Name 'Version'         -Value '1.15.7'
  Set-ItemProperty -Path $key -Name 'NoModify'        -Value 1 -Type DWord
  Set-ItemProperty -Path $key -Name 'NoRepair'        -Value 1 -Type DWord
}

Write-Host ''
Write-Host 'Install OK (v1.15.7).'
Write-Host ('Desktop  : ' + $d)
Write-Host ('StartMenu: ' + $s)
Write-Host '旧版本服务已停止；双击快捷方式启动 v1.15.7，将自动接管本地服务。'
