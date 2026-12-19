param(
 [string]$OutputDirectory,
 [string]$Port='COM12',
 [switch]$ValidateOnly
)
# Standalone read-only test: never source a motion-owner script.
$ErrorActionPreference='Stop'
$culture=[Globalization.CultureInfo]::InvariantCulture
function Parse-DisabledStatus([string]$text){
 if($text -notmatch '(?m)^\s*Enabled\s*:\s*No\s*$' -or $text -notmatch 'Motor drive\s*:\s*disabled,') {throw 'Expected explicitly disabled motor; no control command will be issued'}
 if($text -notmatch 'Motor CAN1\s*:\s*feedback OK' -or $text -notmatch 'fault=0x00' -or $text -notmatch 'bus-off=0(?:\s|$)'){throw 'Feedback/fault guard'}
 $m=[regex]::Match($text,'(?m)^\s*Angle\s*:\s*yaw:([-+0-9.eE]+)\s+rad')
 if(-not $m.Success){throw 'Actual angle missing'}
 $q=[double]::Parse($m.Groups[1].Value,$culture)
 if(-not [double]::IsFinite($q)){throw 'Nonfinite angle'}
 return $q
}
if($ValidateOnly){
 $good="Motor CAN1 : feedback OK`nCAN1 diagnostics : bus-off=0`nMotor drive : disabled, fault=0x00`nEnabled : No`nAngle : yaw:-0.287 rad"
 if([math]::Abs((Parse-DisabledStatus $good)+.287) -gt 1e-10){throw 'Angle parser failed'}
 foreach($bad in @($good.Replace('Enabled : No','Enabled : Yes'),$good.Replace('disabled,','enabled,'),$good.Replace('bus-off=0','bus-off=1'),$good.Replace('fault=0x00','fault=0x01'),$good.Replace('Angle :','Missing :'))){
  $rejected=$false;try{$null=Parse-DisabledStatus $bad}catch{$rejected=$true}
  if(-not $rejected){throw 'Invalid status accepted'}
 }
 Write-Output 'PASS: actual-angle parser and 5 disabled/feedback/field guards; serial not opened.';return
}
if(-not $OutputDirectory -or (Test-Path -LiteralPath $OutputDirectory)){throw 'A new output directory is required'}
$root=New-Item -ItemType Directory -Path $OutputDirectory
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $root 'executed-script.ps1')
$log=[IO.StreamWriter]::new((Join-Path $root 'transactions.jsonl'),$false,[Text.UTF8Encoding]::new($false))
$serial=[IO.Ports.SerialPort]::new($Port,115200,[IO.Ports.Parity]::None,8,[IO.Ports.StopBits]::One)
$serial.DtrEnable=$false;$serial.RtsEnable=$false;$serial.WriteTimeout=600
$frequency=[Diagnostics.Stopwatch]::Frequency
$summary=[ordered]@{success=$false;port=$Port;stopwatch_frequency=$frequency;motion_commands_sent=$false;configuration_written=$false;fresh_encoder_timestamp_available=$false;blocks=@()}
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class AimPollTimer { [DllImport("winmm.dll")] public static extern uint timeBeginPeriod(uint p); [DllImport("winmm.dll")] public static extern uint timeEndPeriod(uint p); }'
function Request-Readonly([ValidateSet('version','status')][string]$Command,[string]$Block){
 $start=[Diagnostics.Stopwatch]::GetTimestamp();$serial.Write($Command+[char]13)
 $first=$null;$reply=''
 do {
  $chunk=$serial.ReadExisting()
  if($chunk.Length -gt 0){if($null -eq $first){$first=[Diagnostics.Stopwatch]::GetTimestamp()};$reply+=$chunk}
  if($reply -match 'QGimbal:/\$\s*$'){break}
  if(([Diagnostics.Stopwatch]::GetTimestamp()-$start)/$frequency -gt 1){throw 'Read-only response timeout; refusing another request'}
  [Threading.Thread]::Sleep(1)
 }while($true)
 $end=[Diagnostics.Stopwatch]::GetTimestamp()
 $q=$null;if($Command -eq 'status'){$q=Parse-DisabledStatus $reply}
 $row=[ordered]@{block=$Block;command=$Command;send_ticks=$start;first_byte_ticks=$first;receive_ticks=$end;response_ms=($end-$start)*1000.0/$frequency;angle_rad=$q;response=$reply}
 $log.WriteLine(($row|ConvertTo-Json -Compress))
 return [pscustomobject]$row
}
try{
 $null=[AimPollTimer]::timeBeginPeriod(1)
 $serial.Open();$serial.DiscardInBuffer()
 $version=Request-Readonly version preflight
 if($version.response -notmatch '2\.0\.8-single-can1-rtt-inner-loop'){throw 'Unexpected firmware'}
 $initial=Request-Readonly status preflight;$summary.initial=$initial
 $plan=@(
  @{name='old_after_reply_100ms';hz=10;seconds=15;after_reply=$true},
  @{name='absolute_30hz';hz=30;seconds=20;after_reply=$false},
  @{name='absolute_60hz';hz=60;seconds=20;after_reply=$false},
  @{name='absolute_100hz';hz=100;seconds=20;after_reply=$false},
  @{name='absolute_30hz_confirm';hz=30;seconds=60;after_reply=$false}
 )
 $summary.plan=$plan
 foreach($block in $plan){
  Write-Output ('Starting '+$block.name+' for '+$block.seconds+' seconds; motor remains disabled.')
  $begin=[Diagnostics.Stopwatch]::GetTimestamp();$next=[double]$begin;$period=$frequency/[double]$block.hz;$missed=0;$count=0
  while(([Diagnostics.Stopwatch]::GetTimestamp()-$begin)/$frequency -lt $block.seconds){
   $now=[Diagnostics.Stopwatch]::GetTimestamp()
   if($now -lt $next){[Threading.Thread]::Sleep(1);continue}
   $row=Request-Readonly status $block.name;$count++
   if($block.after_reply){$next=[Diagnostics.Stopwatch]::GetTimestamp()+$period}else{
    $next+=$period;$now=[Diagnostics.Stopwatch]::GetTimestamp()
    if($now -gt $next){$skip=[math]::Ceiling(($now-$next)/$period);$missed+=$skip;$next+=$skip*$period}
   }
  }
  $summary.blocks+=@{name=$block.name;count=$count;skipped_slots=$missed;elapsed_s=([Diagnostics.Stopwatch]::GetTimestamp()-$begin)/$frequency}
  $log.Flush()
  Write-Output ('Completed '+$block.name+': '+$count+' responses, '+$missed+' skipped slots.')
 }
 $summary.final=Request-Readonly status final
 $summary.disabled_at_end=$true;$summary.success=$true
}catch{
 $summary.error=$_.Exception.Message
 Write-Output ('Stopped read-only test: '+$summary.error)
}finally{
 if($serial.IsOpen){$serial.Close()};$serial.Dispose();$log.Dispose()
 $null=[AimPollTimer]::timeEndPeriod(1)
 $summary|ConvertTo-Json -Depth 8|Set-Content -LiteralPath (Join-Path $root 'summary.json') -Encoding utf8
}
$summary|ConvertTo-Json -Depth 8
if(-not $summary.success){exit 1}
