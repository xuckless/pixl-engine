'use strict';
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('pixlCheck', {
  info: () => ipcRenderer.invoke('info'),
  readPixels: (name) => ipcRenderer.invoke('read-pixels', name),
  save: (text) => ipcRenderer.invoke('save', text),
});
