# Checks a built Nodea MSI for the managed install (managed-install.wxs):
# the hidden properties, the policy and Run values with their conditions,
# then installs it with properties, checks the registry and that the log
# never holds the token, and uninstalls it.
#
#   pwsh packaging/windows/check_msi.ps1 -Msi path\to\Nodea.msi
param([Parameter(Mandatory = $true)][string]$Msi)
$ErrorActionPreference = 'Stop'
$Msi = (Resolve-Path $Msi).Path

function Query($sql) {
  $installer = New-Object -ComObject WindowsInstaller.Installer
  $db = $installer.GetType().InvokeMember('OpenDatabase', 'InvokeMethod', $null, $installer, @($Msi, 0))
  $view = $db.GetType().InvokeMember('OpenView', 'InvokeMethod', $null, $db, @($sql))
  $view.GetType().InvokeMember('Execute', 'InvokeMethod', $null, $view, $null) | Out-Null
  $rows = @()
  while ($true) {
    $record = $view.GetType().InvokeMember('Fetch', 'InvokeMethod', $null, $view, $null)
    if ($null -eq $record) { break }
    $count = $record.GetType().InvokeMember('FieldCount', 'GetProperty', $null, $record, $null)
    $row = @()
    for ($i = 1; $i -le $count; $i++) {
      $row += $record.GetType().InvokeMember('StringData', 'GetProperty', $null, $record, @($i))
    }
    $rows += , $row
  }
  $view.GetType().InvokeMember('Close', 'InvokeMethod', $null, $view, $null) | Out-Null
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($db) | Out-Null
  return , $rows
}

function Fail($message) { Write-Host "::error::$message"; exit 1 }

# Hidden properties: never logged.
$hidden = (Query "SELECT Value FROM Property WHERE Property='MsiHiddenProperties'")[0][0]
Write-Host "MsiHiddenProperties: $hidden"
foreach ($p in 'ENROLLMENT_TOKEN', 'USER_EMAIL') {
  if (($hidden -split ';') -notcontains $p) { Fail "$p is not a hidden property" }
}
$secure = (Query "SELECT Value FROM Property WHERE Property='SecureCustomProperties'")[0][0]
foreach ($p in 'ENROLLMENT_TOKEN', 'USER_EMAIL') {
  if (($secure -split ';') -notcontains $p) { Fail "$p is not a secure property" }
}

# The policy values: deferred custom actions running as the system, their
# command hidden from the log, and only when their property is set.
foreach ($ca in @(
    @('NodeaWriteEnrollmentToken', 'EnrollmentToken', '[ENROLLMENT_TOKEN]', 'ENROLLMENT_TOKEN AND NOT REMOVE~="ALL"'),
    @('NodeaWriteUserEmail', 'UserEmail', '[USER_EMAIL]', 'USER_EMAIL AND NOT REMOVE~="ALL"'))) {
  $id, $name, $value, $condition = $ca
  $row = (Query "SELECT ``Type``, ``Target`` FROM ``CustomAction`` WHERE ``Action``='$id'")
  if ($row.Count -ne 1) { Fail "no custom action $id" }
  $type = [int]$row[0][0]
  Write-Host "$id type $type"
  foreach ($bit in @(@(0x400, 'deferred'), @(0x800, 'not impersonated'), @(0x2000, 'hidden target'))) {
    if (-not ($type -band $bit[0])) { Fail "$id is not $($bit[1])" }
  }
  # Contains, not -like: the brackets of [ENROLLMENT_TOKEN] are wildcards.
  $target = $row[0][1]
  if (-not ($target.Contains('"HKLM\SOFTWARE\Policies\Nodea"') -and $target.Contains("/v $name ") -and
            $target.Contains("/d `"$value`"") -and $target.EndsWith('/reg:64'))) {
    Fail "$id runs the wrong command"
  }
  $seq = (Query "SELECT ``Condition`` FROM ``InstallExecuteSequence`` WHERE ``Action``='$id'")
  if ($seq.Count -ne 1 -or $seq[0][0] -ne $condition) { Fail "$id is scheduled with the wrong condition" }
}
$policyRows = Query "SELECT ``Registry`` FROM ``Registry`` WHERE ``Key``='SOFTWARE\Policies\Nodea'"
if ($policyRows.Count -ne 0) { Fail 'the Registry table writes policy values, which the log would show' }

# The Run value, only on a managed device.
$reg = Query "SELECT ``Root``, ``Key``, ``Name``, ``Value`` FROM ``Registry`` WHERE ``Component_``='NodeaMachineRun'"
if ($reg.Count -ne 1) { Fail "NodeaMachineRun has $($reg.Count) registry rows" }
Write-Host "NodeaMachineRun -> root $($reg[0][0]) $($reg[0][1]) $($reg[0][2]) = $($reg[0][3])"
if ($reg[0][0] -ne '2' -or $reg[0][1] -ne 'Software\Microsoft\Windows\CurrentVersion\Run' -or $reg[0][2] -ne 'Nodea' -or $reg[0][3] -ne '"[INSTALLDIR]Nodea.exe" --autostart') {
  Fail 'NodeaMachineRun writes the wrong value'
}
$component = (Query "SELECT ``Attributes``, ``Condition`` FROM ``Component`` WHERE ``Component``='NodeaMachineRun'")[0]
if (-not ([int]$component[0] -band 256)) { Fail 'NodeaMachineRun is not a 64-bit component' }
if ($component[1] -ne 'ENROLLMENT_TOKEN OR NODEA_EXISTING_TOKEN') { Fail "NodeaMachineRun condition is '$($component[1])'" }
Write-Host 'MSI tables: OK'

# A managed install, then an uninstall.
$token = 'nde_ci_' + [guid]::NewGuid().ToString('N')
$log = Join-Path $env:RUNNER_TEMP 'nodea-install.log'
$p = Start-Process msiexec.exe -Wait -PassThru -ArgumentList @('/i', "`"$Msi`"", '/qn', '/l*v', "`"$log`"", "ENROLLMENT_TOKEN=$token", 'USER_EMAIL=ci@example.com')
if ($p.ExitCode -ne 0) { Get-Content $log -Tail 50; Fail "install failed with $($p.ExitCode)" }
$policy = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Policies\Nodea'
if ($policy.EnrollmentToken -ne $token) { Fail 'EnrollmentToken was not written' }
if ($policy.UserEmail -ne 'ci@example.com') { Fail 'UserEmail was not written' }
$run = (Get-ItemProperty -Path 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run').Nodea
Write-Host "Run value: $run"
if ($run -notlike '*Nodea.exe" --autostart') { Fail 'the Run value is missing or wrong' }
$email = 'ci@example.com'
$leaks = @(Select-String -Path $log -Pattern $token, $email -SimpleMatch)
if ($leaks.Count -gt 0) {
  # Where, with the token masked.
  $leaks | ForEach-Object { Write-Host ($_.Line.Replace($token, '<TOKEN>').Replace($email, '<EMAIL>')) }
  Fail 'the enrollment token or the email is in the installer log'
}
Write-Host 'Install: OK (neither the token nor the email is in the log)'

$p = Start-Process msiexec.exe -Wait -PassThru -ArgumentList @('/x', "`"$Msi`"", '/qn')
if ($p.ExitCode -ne 0) { Fail "uninstall failed with $($p.ExitCode)" }
$run = (Get-ItemProperty -Path 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run' -ErrorAction SilentlyContinue).Nodea
if ($run) { Fail 'the Run value outlived the uninstall' }
$policy = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Policies\Nodea'
if ($policy.EnrollmentToken -ne $token) { Fail 'the uninstall removed the policy values' }
Write-Host 'Uninstall: OK (policy values kept, Run value removed)'
Remove-Item -Path 'HKLM:\SOFTWARE\Policies\Nodea' -Recurse
