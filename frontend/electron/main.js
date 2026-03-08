const { app, BrowserWindow, Menu } = require('electron');
const path = require('path');

let mainWindow;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1200,
    minHeight: 700,
    webPreferences: {
      nodeIntegration: false,
      contextIsolation: true,
      preload: path.join(__dirname, 'preload.js')
    },
    icon: path.join(__dirname, '../public/icon.png'),
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default'
  });

  const isDev = process.env.NODE_ENV === 'development' || !app.isPackaged;

  if (isDev) {
    mainWindow.loadURL('http://localhost:5173');
    mainWindow.webContents.openDevTools();
  } else {
    mainWindow.loadFile(path.join(__dirname, '../dist/index.html'));
  }

  const menuTemplate = [
    {
      label: 'GabiMore',
      submenu: [
        { label: 'Acerca de GabiMore', role: 'about' },
        { type: 'separator' },
        { label: 'Preferencias', accelerator: 'Cmd+,', click: () => {} },
        { type: 'separator' },
        { label: 'Salir', accelerator: 'Cmd+Q', role: 'quit' }
      ]
    },
    {
      label: 'Archivo',
      submenu: [
        { label: 'Nuevo Proyecto', accelerator: 'Cmd+N', click: () => {} },
        { label: 'Abrir Proyecto', accelerator: 'Cmd+O', click: () => {} },
        { label: 'Guardar', accelerator: 'Cmd+S', click: () => {} },
        { label: 'Guardar Como...', accelerator: 'Shift+Cmd+S', click: () => {} },
        { type: 'separator' },
        { label: 'Importar Imagen', accelerator: 'Cmd+I', click: () => {} },
        { label: 'Exportar 3D...', accelerator: 'Cmd+E', click: () => {} },
        { label: 'Generar Ficha Técnica', accelerator: 'Cmd+P', click: () => {} }
      ]
    },
    {
      label: 'Editar',
      submenu: [
        { label: 'Deshacer', accelerator: 'Cmd+Z', role: 'undo' },
        { label: 'Rehacer', accelerator: 'Shift+Cmd+Z', role: 'redo' },
        { type: 'separator' },
        { label: 'Cortar', accelerator: 'Cmd+X', role: 'cut' },
        { label: 'Copiar', accelerator: 'Cmd+C', role: 'copy' },
        { label: 'Pegar', accelerator: 'Cmd+V', role: 'paste' }
      ]
    },
    {
      label: 'Ver',
      submenu: [
        { label: 'Vista Superior', accelerator: 'Cmd+1', click: () => {} },
        { label: 'Vista Frontal', accelerator: 'Cmd+2', click: () => {} },
        { label: 'Vista Lateral', accelerator: 'Cmd+3', click: () => {} },
        { label: 'Vista Perspectiva', accelerator: 'Cmd+4', click: () => {} },
        { type: 'separator' },
        { label: 'Zoom In', accelerator: 'Cmd+Plus', click: () => {} },
        { label: 'Zoom Out', accelerator: 'Cmd+-', click: () => {} },
        { label: 'Ajustar a Ventana', accelerator: 'Cmd+0', click: () => {} },
        { type: 'separator' },
        { label: 'Mostrar Grid', type: 'checkbox', checked: true, click: () => {} },
        { label: 'Mostrar Ejes', type: 'checkbox', checked: true, click: () => {} }
      ]
    },
    {
      label: 'Ayuda',
      submenu: [
        { label: 'Documentación', click: () => {} },
        { label: 'Tutorial', click: () => {} },
        { type: 'separator' },
        { label: 'Reportar un Problema', click: () => {} }
      ]
    }
  ];

  const menu = Menu.buildFromTemplate(menuTemplate);
  Menu.setApplicationMenu(menu);

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(createWindow);

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('activate', () => {
  if (mainWindow === null) {
    createWindow();
  }
});