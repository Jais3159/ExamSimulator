const { app, BrowserWindow, screen, ipcMain } = require('electron');
const path = require('path');

// Disable Chromium window occlusion tracking to prevent transparent window from disappearing when focused on Windows
app.commandLine.appendSwitch('disable-features', 'CalculateNativeWinOcclusion');
app.commandLine.appendSwitch('disable-backgrounding-occluded-windows');

let mainWindow = null;
let isCurrentlyExpanded = false;

function getBounds(isExpanded) {
  const primaryDisplay = screen.getPrimaryDisplay();
  const workArea = primaryDisplay.workArea;
  const margin = 16;

  // Dimensions: 400x600 expanded, 70x70 collapsed launcher
  const width = isExpanded ? 400 : 70;
  const height = isExpanded ? 600 : 70;

  // Bottom-right coordinates
  const x = Math.round(workArea.x + workArea.width - width - margin);
  const y = Math.round(workArea.y + workArea.height - height - margin);

  return { x, y, width, height };
}

function logWindowDiagnostics(tag) {
  if (!mainWindow || mainWindow.isDestroyed()) {
    console.log(`[Diagnostics:${tag}] Window is destroyed or null`);
    return;
  }
  const primaryDisplay = screen.getPrimaryDisplay();
  console.log(`[Diagnostics:${tag}] WorkArea:`, JSON.stringify(primaryDisplay.workArea));
  console.log(`[Diagnostics:${tag}] Bounds:`, JSON.stringify(mainWindow.getBounds()));
  console.log(`[Diagnostics:${tag}] isVisible:`, mainWindow.isVisible());
  console.log(`[Diagnostics:${tag}] isMinimized:`, mainWindow.isMinimized());
  console.log(`[Diagnostics:${tag}] getOpacity:`, mainWindow.getOpacity());
  console.log(`[Diagnostics:${tag}] isAlwaysOnTop:`, mainWindow.isAlwaysOnTop());
}

function createWindow() {
  const bounds = getBounds(false);
  console.log('[Electron] Initial launcher target bounds:', bounds);

  mainWindow = new BrowserWindow({
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    show: true,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    resizable: false,
    hasShadow: false,
    focusable: true,
    backgroundColor: '#00000000',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  });

  mainWindow.setAlwaysOnTop(true, 'screen-saver', 1);
  mainWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

  const isDev = process.env.NODE_ENV === 'development' || !app.isPackaged;
  const devUrl = 'http://localhost:5173';
  const prodPath = path.join(__dirname, '../dist/index.html');

  mainWindow.webContents.on('did-finish-load', () => {
    console.log('[Electron] webContents did-finish-load successfully from:', mainWindow.webContents.getURL());
    mainWindow.showInactive();
    mainWindow.setAlwaysOnTop(true, 'screen-saver', 1);
    logWindowDiagnostics('did-finish-load');
  });

  mainWindow.webContents.on('did-fail-load', (event, errorCode, errorDescription, validatedURL) => {
    console.error(`[Electron] webContents did-fail-load (code: ${errorCode}, desc: ${errorDescription}) on ${validatedURL}`);
    if (validatedURL === devUrl) {
      console.log('[Electron] Falling back to local dist bundle:', prodPath);
      mainWindow.loadFile(prodPath);
    }
  });

  mainWindow.webContents.on('render-process-gone', (event, details) => {
    console.error('[Electron] render-process-gone:', details);
  });

  mainWindow.webContents.on('unresponsive', () => {
    console.warn('[Electron] webContents became unresponsive');
  });

  mainWindow.once('ready-to-show', () => {
    console.log('[Electron] window ready-to-show event fired');
    mainWindow.showInactive();
    mainWindow.setAlwaysOnTop(true, 'screen-saver', 1);
    logWindowDiagnostics('ready-to-show');
  });

  if (isDev) {
    console.log('[Electron] Loading dev server:', devUrl);
    mainWindow.loadURL(devUrl).catch((err) => {
      console.warn('[Electron] loadURL failed, falling back to dist file:', err.message);
      mainWindow.loadFile(prodPath);
    });
  } else {
    console.log('[Electron] Loading production file:', prodPath);
    mainWindow.loadFile(prodPath);
  }

  // Handle display resolution or screen bounds change
  screen.on('display-metrics-changed', () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.setBounds(getBounds(isCurrentlyExpanded));
      mainWindow.webContents.send('display-change');
      logWindowDiagnostics('display-metrics-changed');
    }
  });

  mainWindow.on('closed', () => {
    console.log('[Electron] Window closed');
    mainWindow = null;
  });
}

// IPC listener for expanding/collapsing popup
ipcMain.on('set-expanded', (event, expanded) => {
  isCurrentlyExpanded = Boolean(expanded);
  if (mainWindow && !mainWindow.isDestroyed()) {
    const bounds = getBounds(isCurrentlyExpanded);
    console.log(`[Electron] IPC set-expanded to ${isCurrentlyExpanded}, new bounds:`, bounds);
    mainWindow.setBounds(bounds);
    mainWindow.setAlwaysOnTop(true, 'screen-saver', 1);
    logWindowDiagnostics('after-set-expanded');
  }
});

app.whenReady().then(() => {
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});


