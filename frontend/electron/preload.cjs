const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  isDesktop: true,
  setExpanded: (expanded) => ipcRenderer.send('set-expanded', expanded),
  onDisplayChange: (callback) => ipcRenderer.on('display-change', () => callback()),
});
