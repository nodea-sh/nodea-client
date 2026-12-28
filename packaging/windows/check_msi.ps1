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

# The registry values, their components, conditions and attributes.
$expected = @{
  'NodeaManagedEnrollmentToken' = @('SOFTWARE\Policies\Nodea', 'EnrollmentToken', '[ENROLLMENT_TOKEN]', 'ENROLLMENT_TOKEN', $true)
  'NodeaManagedUserEmail'       = @('SOFTWARE\Policies\Nodea', 'UserEmail', '[USER_EMAIL]', 'USER_EMAIL', $true)
  'NodeaMachineRun'             = @('Software\Microsoft\Windows\CurrentVersion\Run', 'Nodea', '"[INSTALLDIR]Nodea.exe" --autostart', 'ENROLLMENT_TOKEN OR NODEA_EXISTING_TOKEN', $false)
}
foreach ($component in $expected.Keys) {
  $key, $name, $value, $condition, $permanent = $expected[$component]
  $reg = Query "SELECT ``Root``, ``Key``, ``Name``, ``Value`` FROM ``Registry`` WHERE ``Component_``='$component'"
  if ($reg.Count -ne 1) { Fail "$component has $($reg.Count) registry rows" }
  Write-Host "$component -> root $($reg[0][0]) $($reg[0][1]) $($reg[0][2]) = $($reg[0][3])"
  if ($reg[0][0] -ne '2' -or $reg[0][1] -ne $key -or $reg[0][2] -ne $name -or $reg[0][3] -ne $value) {
    Fail "$component writes the wrong value"
  }
  $attributes = [int](Query "SELECT ``Attributes`` FROM ``Component`` WHERE ``Component``='$component'")[0][0]
  if (-not ($attributes -band 256)) { Fail "$component is not a 64-bit component" }
  if ([bool]($attributes -band 16) -ne $permanent) { Fail "$component permanent should be $permanent" }
  $cond = (Query "SELECT ``Condition`` FROM ``Component`` WHERE ``Component``='$component'")[0][0]
  if ($cond -ne $condition) { Fail "$component condition is '$cond', expected '$condition'" }
}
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
$leaks = @(Select-String -Path $log -Pattern $token -SimpleMatch)
if ($leaks.Count -gt 0) {
  # Where, with the token masked.
  $leaks | ForEach-Object { Write-Host ($_.Line.Replace($token, '<TOKEN>')) }
  Fail 'the enrollment token is in the installer log'
}
Write-Host 'Install: OK (the token is not in the log)'

$p = Start-Process msiexec.exe -Wait -PassThru -ArgumentList @('/x', "`"$Msi`"", '/qn')
if ($p.ExitCode -ne 0) { Fail "uninstall failed with $($p.ExitCode)" }
$run = (Get-ItemProperty -Path 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run' -ErrorAction SilentlyContinue).Nodea
if ($run) { Fail 'the Run value outlived the uninstall' }
$policy = Get-ItemProperty -Path 'HKLM:\SOFTWARE\Policies\Nodea'
if ($policy.EnrollmentToken -ne $token) { Fail 'the uninstall removed the policy values' }
Write-Host 'Uninstall: OK (policy values kept, Run value removed)'
Remove-Item -Path 'HKLM:\SOFTWARE\Policies\Nodea' -Recurse
