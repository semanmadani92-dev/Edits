<#
  Renders the sword fight on this computer's graphics card, start to finish, without asking anything.

    1. gets Blender, ffmpeg, the project code and the scenery (skips whatever is already here)
    2. renders a quick low-resolution preview of the whole fight and saves it as a video
    3. renders every frame in full quality, one file per frame
    4. makes the finished video, and joins it to the castle walk if walk_with_sound.mp4 is in the output folder

  Safe to stop at any time (create a file called STOP in the output folder, or shut the computer down): start it again and it
  carries on with the first missing frame. It restarts Blender by itself after a crash or a hang, waits while the computer
  runs on battery, and keeps the computer awake only while it works. Progress is always in STATUS.txt.
#>
param(
  [Parameter(Mandatory = $true)][string]$Commit,          # exact version of the project code (40 characters)
  [Parameter(Mandatory = $true)][string]$Output,          # folder for STATUS.txt and the finished videos
  [string]$Work = (Join-Path $env:LOCALAPPDATA 'edits-render'),
  [int]$First = 1675, [int]$Last = 2551,
  [int]$ChunkSize = 200,                                  # frames per Blender start: keeps memory use flat
  [double]$HangMinutes = 20,                                # no new frame for this long = stuck
  [int]$MaxFails = 4,                                     # give up after this many starts in a row without a new frame
  [int]$Poll = 5,                                         # seconds between looks at the render
  [switch]$SkipPreview
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$BlenderVersion = '5.3.1'
$Repo = 'semanmadani92-dev/Edits'
$IsWin = [IO.Path]::DirectorySeparatorChar -eq '\'
$LogFile = Join-Path $Work 'render.log'
$StatusFile = Join-Path $Output 'STATUS.txt'
$StopFile = Join-Path $Output 'STOP'
$script:Stage = 'starting'

function Write-Log([string]$Text) {
  $line = '{0:yyyy-MM-dd HH:mm:ss}  {1}' -f (Get-Date), $Text
  for ($i = 0; $i -lt 5; $i++) { try { [IO.File]::AppendAllText($LogFile, $line + "`r`n"); break } catch { Start-Sleep -Milliseconds 200 } }
}

function Write-Status([string]$Text) {                    # never let a locked or syncing status file stop the render
  $body = "$($script:Stage)`r`n$Text`r`nupdated $((Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))`r`n"
  try { [IO.File]::WriteAllText($StatusFile, $body) } catch { Write-Log "status file busy: $($_.Exception.Message)" }
}

function Test-Stop {
  if (Test-Path -LiteralPath $StopFile) { throw 'STOPPED: a file called STOP is in the output folder. Delete it and start again to carry on.' }
}

function Set-Awake([bool]$On) {                           # like a video player: no sleep while working, back to normal after
  if (-not $IsWin) { return }
  if (-not ('EditsRender.Power' -as [type])) {
    Add-Type -Namespace EditsRender -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
  }
  $flags = if ($On) { [uint32]2147483649 } else { [uint32]2147483648 }     # CONTINUOUS + SYSTEM_REQUIRED / CONTINUOUS
  [void][EditsRender.Power]::SetThreadExecutionState($flags)
}

# Empty text = fine to render. A charger that is too weak lets the battery sink even while plugged in: then rest and recharge.
$script:Resting = $false
function Get-PowerProblem {
  if (-not $IsWin) { return '' }
  try {
    Add-Type -AssemblyName System.Windows.Forms
    $s = [System.Windows.Forms.SystemInformation]::PowerStatus
    $pct = [int](100 * $s.BatteryLifePercent)
    if ($s.PowerLineStatus.ToString() -eq 'Offline') { return 'plug the charger in and it carries on by itself' }
    if ($s.BatteryChargeStatus.ToString() -match 'NoSystemBattery|Unknown') { return '' }
    if ($pct -lt 25) { $script:Resting = $true }
    if ($pct -ge 60) { $script:Resting = $false }
    if ($script:Resting) { return "the charger cannot keep up, recharging to 60 % first (now $pct %)" }
    return ''
  } catch { return '' }
}

function Get-Download([string]$Url, [string]$Path) {      # to a temporary name first, so half a download never counts
  $part = "$Path.part"
  for ($try = 1; $try -le 5; $try++) {
    Test-Stop
    try {
      if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
      Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $part -TimeoutSec 1800
      if ((Get-Item -LiteralPath $part).Length -gt 0) { Move-Item -LiteralPath $part -Destination $Path -Force; return }
      throw 'empty download'
    } catch {
      Write-Log "download $Url failed (try $try of 5): $($_.Exception.Message)"
      if ($try -eq 5) { throw "Could not download $Url" }
      Start-Sleep -Seconds (5 * $try)
    }
  }
}

function Get-Text([string]$Url) {
  $c = (Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 60).Content
  if ($c -is [byte[]]) { $c = [Text.Encoding]::ASCII.GetString($c) }
  return [string]$c
}

function Expand-Zip([string]$Zip, [string]$Dest) {        # unpack next to the target, then rename: all or nothing
  $tmp = "$Dest.unpacking"
  if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  [IO.Compression.ZipFile]::ExtractToDirectory($Zip, $tmp)
  $inner = @(Get-ChildItem -LiteralPath $tmp)
  if ($inner.Count -eq 1 -and $inner[0].PSIsContainer) {
    Move-Item -LiteralPath $inner[0].FullName -Destination $Dest
    Remove-Item -LiteralPath $tmp -Recurse -Force
  } else { Move-Item -LiteralPath $tmp -Destination $Dest }
}

function Install-Tools {
  $script:Blender = Join-Path $Work "blender-$BlenderVersion-windows-x64\blender.exe"
  if (-not (Test-Path -LiteralPath $script:Blender)) {
    Write-Status 'downloading Blender'
    $zip = Join-Path $Work "blender-$BlenderVersion-windows-x64.zip"
    $base = 'https://download.blender.org/release/Blender' + $BlenderVersion.Substring(0, 3)
    $sums = Get-Text "$base/blender-$BlenderVersion.sha256"
    $want = (($sums -split "`n" | Where-Object { $_ -match 'windows-x64\.zip' }) -split '\s+')[0]
    if (-not (Test-Path -LiteralPath $zip) -or (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $want) { Get-Download "$base/blender-$BlenderVersion-windows-x64.zip" $zip }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $want) { Remove-Item -LiteralPath $zip -Force; throw 'The Blender download is damaged (checksum differs).' }
    Expand-Zip $zip (Join-Path $Work "blender-$BlenderVersion-windows-x64")
  }
  $ffdir = Join-Path $Work 'ffmpeg'
  if (-not (Test-Path -LiteralPath (Join-Path $ffdir 'bin\ffmpeg.exe'))) {
    Write-Status 'downloading ffmpeg'
    $zip = Join-Path $Work 'ffmpeg.zip'
    $url = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'
    Get-Download $url $zip
    $want = ((Get-Text "$url.sha256").Trim() -split '\s+')[0]
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $want) { Remove-Item -LiteralPath $zip -Force; throw 'The ffmpeg download is damaged (checksum differs).' }
    if (Test-Path -LiteralPath $ffdir) { Remove-Item -LiteralPath $ffdir -Recurse -Force }
    Expand-Zip $zip $ffdir
  }
  $script:FFmpeg = Join-Path $ffdir 'bin\ffmpeg.exe'
  $script:FFprobe = Join-Path $ffdir 'bin\ffprobe.exe'

  $script:Code = Join-Path $Work ('code-' + $Commit.Substring(0, 12))
  if (-not (Test-Path -LiteralPath (Join-Path $script:Code 'render_fight.py'))) {
    Write-Status 'downloading the project code'
    $zip = Join-Path $Work "code-$Commit.zip"
    Get-Download "https://codeload.github.com/$Repo/zip/$Commit" $zip
    if (Test-Path -LiteralPath $script:Code) { Remove-Item -LiteralPath $script:Code -Recurse -Force }
    Expand-Zip $zip $script:Code
  }
  # one scenery folder shared by every version of the code
  $assets = Join-Path $Work 'assets'
  $old = Join-Path $Work 'code\assets'
  if (-not (Test-Path -LiteralPath $assets)) {
    if (Test-Path -LiteralPath $old) { Move-Item -LiteralPath $old -Destination $assets } else { [void](New-Item -ItemType Directory -Force $assets) }
  }
  $link = Join-Path $script:Code 'assets'
  if (-not (Test-Path -LiteralPath $link)) { [void](New-Item -ItemType Junction -Path $link -Target $assets) }
  $done = Join-Path $assets 'land-complete.txt'
  if (-not (Test-Path -LiteralPath $done)) {
    Write-Status 'checking the scenery (about 800 MB the first time)'
    $py = (Get-ChildItem -LiteralPath (Split-Path $script:Blender) -Recurse -Filter python.exe | Select-Object -First 1).FullName
    for ($try = 1; $true; $try++) {
      Test-Stop
      $log = Join-Path $Work 'assets.log'
      $p = Start-Process -FilePath $py -ArgumentList 'getassets.py', '--land' -WorkingDirectory $script:Code -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError (Join-Path $Work 'assets.err')
      [void]$p.Handle                                      # without this, ExitCode stays empty in Windows PowerShell
      $p.WaitForExit()
      $bad = @(Select-String -LiteralPath $log -Pattern 'FAILED')
      if ($p.ExitCode -eq 0 -and $bad.Count -eq 0) { break }
      Write-Log "scenery incomplete (try $try): exit $($p.ExitCode), $($bad.Count) failed"
      if ($try -ge 4) { throw 'Some scenery files could not be downloaded. Details are in assets.log.' }
      Start-Sleep -Seconds 15
    }
    [IO.File]::WriteAllText($done, (Get-Date).ToString('s'))
  }
}

function Test-Png([string]$Path) {                        # a whole PNG starts with its signature and ends with IEND
  try {
    $f = [IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
    try {
      if ($f.Length -lt 10000) { return $false }
      $a = New-Object byte[] 4; [void]$f.Read($a, 0, 4)
      [void]$f.Seek(-8, 'End'); $b = New-Object byte[] 4; [void]$f.Read($b, 0, 4)
      return ($a[0] -eq 0x89 -and $a[1] -eq 0x50 -and [Text.Encoding]::ASCII.GetString($b) -eq 'IEND')
    } finally { $f.Dispose() }
  } catch { return $false }
}

function Get-Missing([string]$Dir, [int[]]$Frames) {
  $todo = New-Object System.Collections.Generic.List[int]
  foreach ($n in $Frames) {
    $p = Join-Path $Dir ('f_{0:D4}.png' -f $n)
    if (-not (Test-Path -LiteralPath $p)) { $todo.Add($n); continue }
    if (-not (Test-Png $p)) { Write-Log "frame $n is damaged, rendering it again"; Remove-Item -LiteralPath $p -Force; $todo.Add($n) }
  }
  return , $todo.ToArray()
}

function Get-GpuLine {
  try { return (& nvidia-smi '--query-gpu=temperature.gpu,power.draw,memory.used' '--format=csv,noheader' | Select-Object -First 1) } catch { return 'n/a' }
}

function Invoke-Frames([string]$Dir, [int[]]$Frames, [string[]]$Quality) {
  [void](New-Item -ItemType Directory -Force $Dir)
  $fails = 0
  while ($true) {
    $missing = Get-Missing $Dir $Frames
    if ($missing.Count -eq 0) { return }
    Test-Stop
    while ($why = Get-PowerProblem) { Write-Status "PAUSED: $why ($($Frames.Count - $missing.Count) of $($Frames.Count) frames done)"; Test-Stop; Start-Sleep -Seconds 30 }
    $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Dir))).AvailableFreeSpace / 1GB
    if ($free -lt 8) { throw ('Only {0:N1} GB free on the disk; 8 GB are needed.' -f $free) }
    $chunk = @($missing | Select-Object -First $ChunkSize)
    $list = Join-Path $Dir 'todo.txt'
    [IO.File]::WriteAllText($list, ($chunk -join ','))
    $log = Join-Path $Dir 'blender.log'
    $err = Join-Path $Dir 'blender.err'
    $argv = @('-b', '--factory-startup', '--python-exit-code', '3', '-P', 'render_fight.py', '--', '--out', "`"$Dir`"", '--frames-file', "`"$list`"", '--device', 'gpu', '--need-gpu', '--resume') + $Quality
    if ($fails -ge 2) { $argv += @('--tile', '1024') }     # second failure in a row: use less graphics memory
    Write-Log "Blender start: $($chunk.Count) frames, first $($chunk[0]) (failures in a row: $fails)"
    $p = Start-Process -FilePath $script:Blender -ArgumentList $argv -WorkingDirectory $script:Code -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $err
    [void]$p.Handle
    try { $p.PriorityClass = 'BelowNormal' } catch { }     # the computer stays usable
    $t0 = Get-Date; $lastNew = $t0; $before = $missing.Count; $left = $before; $why = ''; $firstAt = $null; $firstLeft = 0
    try {
      while (-not $p.HasExited) {
        Start-Sleep -Seconds $Poll
        $now = @($Frames | Where-Object { -not [IO.File]::Exists((Join-Path $Dir ('f_{0:D4}.png' -f $_))) }).Count
        if ($now -lt $left) { $left = $now; $lastNew = Get-Date; if (-not $firstAt) { $firstAt = $lastNew; $firstLeft = $now } }
        $msg = "$($Frames.Count - $left) of $($Frames.Count) frames done"
        if ($firstAt -and $firstLeft -gt $left) {
          $sec = ($lastNew - $firstAt).TotalSeconds / ($firstLeft - $left)
          $msg += "`r`n{0:N1} seconds per frame, about {1:N1} hours left in this step" -f $sec, ($sec * $left / 3600)
        } else { $msg += "`r`nloading the scene" }
        Write-Status "$msg`r`ngraphics card: $(Get-GpuLine)"
        if (Test-Path -LiteralPath $StopFile) { $why = 'stop'; break }
        if (Get-PowerProblem) { $why = 'battery'; break }
        if (((Get-Date) - $lastNew).TotalMinutes -gt $HangMinutes) { $why = 'hang'; break }
      }
    } finally {
      if (-not $p.HasExited) { try { $p.Kill(); $p.WaitForExit() } catch { } }      # only the Blender started above
    }
    $p.WaitForExit()
    $code = $p.ExitCode
    $made = $before - (Get-Missing $Dir $Frames).Count
    Write-Log "Blender ended: exit $code $why, $made new frames in $([int]((Get-Date) - $t0).TotalMinutes) min"
    if ($why -eq 'stop') { Test-Stop }
    if ($why -eq 'battery') { continue }
    if ($made -gt 0) { $fails = 0 } else {
      $fails++
      $tail = (@(Get-Content -LiteralPath $log -Tail 12 -ErrorAction SilentlyContinue) + @(Get-Content -LiteralPath $err -Tail 12 -ErrorAction SilentlyContinue)) -join "`r`n"
      Write-Log "last lines of Blender:`r`n$tail"
      if ($fails -ge $MaxFails) { throw "Blender failed $fails times in a row without finishing a frame. Details are in render.log." }
      Start-Sleep -Seconds (10 * $fails * [Math]::Min(1, $Poll))
    }
  }
}

function Invoke-FF([string]$Exe, [string]$Arguments) {
  $o = Join-Path $Work 'ff.out'; $e = Join-Path $Work 'ff.err'
  $p = Start-Process -FilePath $Exe -ArgumentList $Arguments -WindowStyle Hidden -PassThru -RedirectStandardOutput $o -RedirectStandardError $e
  [void]$p.Handle
  $p.WaitForExit()
  if ($p.ExitCode -ne 0) { throw "ffmpeg failed: $((Get-Content -LiteralPath $e -Tail 5) -join ' ')" }
  return ((Get-Content -LiteralPath $o) -join "`n")
}

function Get-FrameCount([string]$Path) {
  return [int]((Invoke-FF $script:FFprobe "-v error -count_packets -select_streams v:0 -show_entries stream=nb_read_packets -of csv=p=0 `"$Path`"").Trim().Trim(','))
}

function Get-Numbered([string]$Dir, [int[]]$Frames) {      # ffmpeg wants consecutive numbers: list the frames instead
  $list = Join-Path $Dir 'list.txt'
  $lines = $Frames | ForEach-Object { "file 'f_{0:D4}.png'" -f $_ }
  [IO.File]::WriteAllText($list, ($lines -join "`n") + "`n")
  return $list
}

function New-Video([string]$Dir, [int[]]$Frames, [double]$Fps, [int]$Crf, [string]$Target) {
  $list = Get-Numbered $Dir $Frames
  $tmp = Join-Path $Work 'encoding.mp4'
  [void](Invoke-FF $script:FFmpeg "-v error -y -r $Fps -f concat -safe 0 -i `"$list`" -c:v libx264 -crf $Crf -preset slow -pix_fmt yuv420p -color_primaries bt709 -color_trc iec61966-2-1 -video_track_timescale 15360 `"$tmp`"")
  $n = Get-FrameCount $tmp
  if ($n -ne $Frames.Count) { throw "The video has $n frames instead of $($Frames.Count)." }
  Move-Item -LiteralPath $tmp -Destination $Target -Force
}

function Join-Film([string]$Fight) {
  $walk = Join-Path $Output 'walk_with_sound.mp4'         # the first film's picture with the sound of the whole film
  if (-not (Test-Path -LiteralPath $walk)) { return $false }
  $script:Stage = 'joining the films'
  Write-Status 'castle walk + fight'
  $v = Join-Path $Work 'walk_video.mp4'; $list = Join-Path $Work 'join.txt'; $tmp = Join-Path $Work 'joined.mp4'
  [void](Invoke-FF $script:FFmpeg "-v error -y -i `"$walk`" -map 0:v -c copy `"$v`"")
  [IO.File]::WriteAllText($list, "file '$($v.Replace('\', '/'))'`nfile '$($Fight.Replace('\', '/'))'`n")
  [void](Invoke-FF $script:FFmpeg "-v error -y -f concat -safe 0 -i `"$list`" -i `"$walk`" -map 0:v -map 1:a -c copy -movflags +faststart `"$tmp`"")
  $want = (Get-FrameCount $v) + ($Last - $First + 1)
  $n = Get-FrameCount $tmp
  if ($n -ne $want) { throw "The joined film has $n frames instead of $want." }
  Move-Item -LiteralPath $tmp -Destination (Join-Path $Output 'castle_and_fight.mp4') -Force
  return $true
}

# ---------------------------------------------------------------------------------------------------------- main
if ($Commit -notmatch '^[0-9a-f]{40}$') { throw 'Commit must be the full 40-character id.' }
if ($Last -lt $First) { throw 'Last must not be smaller than First.' }
[void](New-Item -ItemType Directory -Force $Work)
[void](New-Item -ItemType Directory -Force $Output)
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
try { $lock = [IO.File]::Open((Join-Path $Work 'render.lock'), 'OpenOrCreate', 'ReadWrite', 'None') } catch { Write-Output 'The render is already running.'; exit 2 }
$exit = 0
try {
  Set-Awake $true
  Test-Stop
  Write-Log "==== start, code $Commit"
  $script:Stage = 'STEP 1 of 4: getting everything ready'
  Install-Tools
  $all = [int[]]($First..$Last)
  $tag = $Commit.Substring(0, 12)

  if (-not $SkipPreview) {
    $script:Stage = 'STEP 2 of 4: quick preview'
    $some = [int[]]($all | Where-Object { ($_ - $First) % 2 -eq 0 })
    $film = Join-Path $Output 'fight_preview.mp4'
    $mark = Join-Path $Work "preview-$tag.done"
    if (-not (Test-Path -LiteralPath $mark)) {
      $dir = Join-Path $Work "preview-$tag"
      Invoke-Frames $dir $some @('--size', '540x960', '--samples', '24', '--noise', '0.05')
      New-Video $dir $some 15 20 $film
      [IO.File]::WriteAllText($mark, (Get-Date).ToString('s'))
    }
  }
  $script:Stage = 'STEP 3 of 4: full quality'
  $dir = Join-Path $Work "full-$tag"
  Invoke-Frames $dir $all @('--size', '1080x1920')
  $script:Stage = 'STEP 4 of 4: making the video'
  Write-Status 'encoding'
  $fight = Join-Path $Output 'fight_full.mp4'
  New-Video $dir $all 30 14 $fight
  $joined = Join-Film $fight
  $script:Stage = 'FINISHED'
  if ($joined) { Write-Status 'The whole film is castle_and_fight.mp4 in this folder.' }
  else { Write-Status 'The fight is fight_full.mp4 in this folder. Put walk_with_sound.mp4 here and start again to join the two films.' }
  Write-Log 'finished'
} catch {
  $m = $_.Exception.Message
  Write-Log "ended: $m`r`n$($_.ScriptStackTrace)"
  $script:Stage = if ($m -like 'STOPPED*') { 'STOPPED' } else { 'PROBLEM' }
  Write-Status $m
  $exit = 1
} finally {
  Set-Awake $false
  $lock.Dispose()
}
exit $exit
