'use strict';
// The JPEG XL HDR check (PIXL Pass 76): Playroom's Electron, with the
// JXLImageFormat feature Playroom would turn on, showing the files make.sh
// wrote beside this one. `npm start`; `npm run without-flag` leaves the
// feature off. `--selftest` decodes everything, saves and quits.
const { app, BrowserWindow, ipcMain, screen } = require('electron');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const here = __dirname;
const withoutFlag = process.argv.includes('--without-jxl-flag');
const selftest = process.argv.includes('--selftest');
if (!withoutFlag) app.commandLine.appendSwitch('enable-features', 'JXLImageFormat');

const pixels = JSON.parse(fs.readFileSync(path.join(here, 'pixels.json'), 'utf8'));

ipcMain.handle('info', () => ({
  electron: process.versions.electron,
  chrome: process.versions.chrome,
  platform: `${process.platform} ${process.arch} ${os.release()}`,
  jxlFlag: !withoutFlag,
  selftest,
  pixels,
  displays: screen.getAllDisplays().map((d) => ({
    label: d.label,
    internal: d.internal,
    size: d.size,
    scaleFactor: d.scaleFactor,
    colorSpace: d.colorSpace,
    colorDepth: d.colorDepth,
    depthPerComponent: d.depthPerComponent,
  })),
}));

ipcMain.handle('read-pixels', (_event, name) => {
  if (!Object.hasOwn(pixels, name)) throw new Error(`not a pixels file: ${name}`);
  return fs.readFileSync(path.join(here, name));
});

ipcMain.handle('save', (_event, text) => {
  const name = selftest
    ? 'results-selftest.json'
    : withoutFlag
      ? 'results-without-flag.json'
      : 'results.json';
  const file = path.join(here, name);
  fs.writeFileSync(file, text);
  if (selftest) setImmediate(() => app.quit());
  return file;
});

if (selftest) {
  setTimeout(() => {
    console.error('selftest: no results after 120 s');
    app.exit(1);
  }, 120_000).unref();
}

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1500,
    height: 1000,
    show: !selftest,
    backgroundColor: '#262626',
    title: 'PIXL JPEG XL HDR check',
    webPreferences: {
      preload: path.join(here, 'preload.js'),
      contextIsolation: true,
      sandbox: true,
    },
  });
  win.loadFile(path.join(here, 'index.html'));
});

app.on('window-all-closed', () => app.quit());
