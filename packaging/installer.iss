; Inno Setup script for 2048 Net Trainer (Windows x64)
#define MyAppName "2048 Net Trainer"
#define MyAppVersion "0.2.0"
#define MyAppPublisher "TEMKENG"
#define MyAppExeName "2048NetTrainer.exe"

[Setup]
AppId={{8D6B2A1E-5B74-4F5A-9C3D-2048ABCDEF01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\2048NetTrainer
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=2048NetTrainer-Setup-{#MyAppVersion}
SetupIconFile=assets\nettrainer.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\dist\2048NetTrainer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
