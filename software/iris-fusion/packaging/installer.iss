; IRIS Fusion per-user offline installer (r3 §18.1–§18.3). Build with packaging\build_windows.ps1.
; Publisher identity and code signing are owner dependencies (audit E-05); this script produces unsigned internal builds.

#ifndef AppVersion
  #define AppVersion "0.1.11"
#endif
#ifndef BuildRoot
  #define BuildRoot "..\dist"
#endif
#ifdef QualificationBuild
  ; Separate identity for install/uninstall tests; never replace the operator's app.
  #define AppName "IRIS Fusion Qualification"
  #define AppIdentity "{{7451C793-73F0-4A07-98C8-78B2093296A9}"
  #define OutputFolder "qualification-installer"
#else
  #define AppName "IRIS Fusion"
  #define AppIdentity "{{6F3B9C52-8E1A-4D7B-9C4E-2A51F0D7B8E3}"
  #define OutputFolder "installer"
#endif
#define AppExe "IRIS Fusion.exe"

[Setup]
AppId={#AppIdentity}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
; Set publisher metadata when a distribution identity is approved.
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
; Per-user, no elevation: {autopf} resolves to %LOCALAPPDATA%\Programs.
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DefaultGroupName={#AppName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Windows 10 1809 is Qt 6.11's minimum; the declared product targets are Windows 10 22H2 and Windows 11.
MinVersion=10.0.17763
OutputDir={#BuildRoot}\{#OutputFolder}
OutputBaseFilename=IRIS-Fusion-Setup-{#AppVersion}-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName} {#AppVersion}
; Refuse to install while the application or a worker job is running (r3 §18.3).
AppMutex=IRISFusion.AppMutex,IRISFusion.WorkerMutex
CloseApplications=no
ChangesEnvironment=no
ChangesAssociations=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[InstallDelete]
; Never mix old and new DLL sets during an upgrade (r3 §18.3): remove the previous runtime folder first.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#BuildRoot}\IRIS Fusion\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#BuildRoot}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[Code]
// Uninstall removes only application binaries by default. App-owned settings/caches are removed only if the user
// agrees. Original videos and exported run packages live in user-chosen folders and are never touched.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  SettingsDir, CacheDir: String;
begin
#ifdef QualificationBuild
  // Test installs never offer to delete the real user's settings or prepared data.
  Exit;
#endif
  if CurUninstallStep = usPostUninstall then
  begin
    SettingsDir := ExpandConstant('{userappdata}\IRIS Fusion');
    // Prepared GDS layouts are durable user outputs, not disposable application cache.
    CacheDir := ExpandConstant('{localappdata}\IRIS Fusion\cache');
    // Silent uninstalls never delete settings or caches; interactive ones ask, defaulting to "No".
    if (not UninstallSilent) and (DirExists(SettingsDir) or DirExists(CacheDir)) and
       (MsgBox('Also remove IRIS Fusion settings and application caches?' + #13#10 +
               'Your videos and exported inspection packages are not affected.',
               mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES) then
    begin
      DelTree(SettingsDir, True, True, True);
      DelTree(CacheDir, True, True, True);
    end;
  end;
end;
