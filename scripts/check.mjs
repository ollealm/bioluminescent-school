// Exercise the actual canvas, shader programs and device-loss path in Chrome.
// Use software rendering on CI, where there is no physical GPU.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

let browser, server;

before(async () => {
  server = await createServer({
    configFile: false,
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null },
  });
  await server.listen();
  browser = await chromium.launch({
    channel: "chrome",
    args: process.env.CI
      ? ["--use-angle=swiftshader", "--enable-unsafe-webgpu", "--enable-unsafe-swiftshader"]
      : ["--enable-gpu"],
  });
});

after(async () => {
  await browser?.close();
  await server?.close();
});

async function openSchool(t, backend, { touch = false, query = "", reducedMotion = "no-preference" } = {}) {
  const page = await browser.newPage({ viewport: { width: 800, height: 500 }, hasTouch: touch, reducedMotion });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
    if (m.type() === "warning" && m.text().startsWith("[webgpu]")) t.diagnostic(m.text());
  });
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  await page.route("**/favicon.ico", (route) => route.fulfill({ status: 204 }));
  await page.addInitScript(() => {
    // The test provides the clock and seed. Disable both live frame sources.
    let seed = 4236;
    Math.random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
    window.requestAnimationFrame = window.setInterval = () => 0;
  });
  await page.goto(`${server.resolvedUrls.local[0]}?backend=${backend}&governOff${query}`);
  await page.waitForFunction(() => window.swarm, null, { polling: 50 });
  assert.equal(await page.evaluate(() => swarm.readState ? "gpu" : "cpu"), backend);
  return page;
}

for (const backend of ["gpu", "cpu"]) {
  test(`${backend} steps through all moods and releases touches without breaking mouse hover`, async (t) => {
    const page = await openSchool(t, backend, { touch: true, query: "&count=1000" });
    const result = await page.evaluate(async (software) => {
      const moods = [];
      for (const name of swarm.moodNames) {
        swarm.forceMood(name);
        for (let i = 0; i < 5; i++) swarm.update(1 / 60);
        const state = swarm.readState ? await swarm.readState() : swarm;
        if (!state.pos.every(Number.isFinite) || !state.vel.every(Number.isFinite)) {
          throw new Error(`Invalid particle state during ${name}`);
        }
        moods.push(swarm.moodName);
      }
      const canvas = document.querySelector("canvas");
      const { width, height } = canvas;
      const visible = (pixels) => pixels.some((v, i) => i % 4 === 3 && v > 16);
      if (software && swarm.readState) {
        // SwiftShader can lose the device presenting to a headless Linux
        // canvas. Run both render passes into a GPU texture of the same
        // size and format, and read it back without the browser compositor.
        const ctx = canvas.getContext("webgpu");
        const { device, format } = ctx.getConfiguration();
        const texture = device.createTexture({
          size: { width, height }, format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const bytesPerRow = Math.ceil(width * 4 / 256) * 256;
        const buffer = device.createBuffer({
          size: bytesPerRow * height,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        try {
          ctx.getCurrentTexture = () => texture;
          window.__render();
          const encoder = device.createCommandEncoder();
          encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, { width, height });
          device.queue.submit([encoder.finish()]);
          await buffer.mapAsync(GPUMapMode.READ);
          return { moods, visible: visible(new Uint8Array(buffer.getMappedRange())) };
        } finally {
          delete ctx.getCurrentTexture;
          texture.destroy();
          buffer.destroy();
        }
      }
      window.__render();
      const ctx = new OffscreenCanvas(width, height).getContext("2d");
      ctx.drawImage(canvas, 0, 0);
      return { moods, visible: visible(ctx.getImageData(0, 0, width, height).data) };
    }, !!process.env.CI);
    assert.deepEqual(result.moods, ["cruise", "turn", "mill", "hover", "startle", "contract"]);
    assert.ok(result.visible);
    await page.touchscreen.tap(400, 250);
    assert.equal(await page.evaluate(() => swarm.pointerActive), false);
    if (backend === "gpu") assert.ok(await page.evaluate(() => swarm.lureInterest > 0));
    await page.mouse.click(400, 250);
    assert.equal(await page.evaluate(() => swarm.pointerActive), true);
    await page.evaluate(() => {
      const touch = { pointerId: 7, pointerType: "touch", bubbles: true };
      document.body.dispatchEvent(new PointerEvent("pointerdown", touch));
      document.body.dispatchEvent(new PointerEvent("pointercancel", touch));
    });
    assert.equal(await page.evaluate(() => swarm.pointerActive), false);
  });
}

test("Reset restores the shipped feel and honors reduced motion and touch density", async (t) => {
  const page = await openSchool(t, "cpu", {
    touch: true, reducedMotion: "reduce", query: "&feel=site-default",
  });
  assert.equal(await page.evaluate(() => swarm.params.swim), 0);
  await page.keyboard.press("d");
  await page.getByRole("button", { name: "turn", exact: true }).dispatchEvent("click");
  await page.getByRole("button", { name: /Reset/ }).dispatchEvent("click");
  const state = await page.evaluate(() => swarm.getSnapshot());
  assert.equal(state.params.swim, 1);
  assert.equal(state.params.timeScale, 0.5);
  assert.equal(state.count, 2200);
  assert.equal(await page.evaluate(() => swarm.forcedMood), null);
  assert.ok(!new URL(page.url()).searchParams.has("feel"));
});

test("GPU retries once, then applies CPU tuning and retains live edits", async (t) => {
  const page = await openSchool(t, "gpu", { query: "&count=25000" });
  await page.evaluate(() => { swarm.params.cohesion = 1.7; });
  for (const gpu of [true, false]) {
    const old = await page.evaluateHandle(() => swarm);
    await page.evaluate(() => window.__gpuDevice.destroy());
    await page.waitForFunction((previous) => swarm !== previous, old, { polling: 50 });
    await old.dispose();
    const snapshot = await page.evaluate(() => swarm.getSnapshot());
    assert.equal(snapshot.params.cohesion, 1.7);
    assert.equal(snapshot.count, gpu ? 25000 : 2500);
    assert.equal(snapshot.params.maxSpeed, gpu ? 5 : 4);
    assert.equal(snapshot.params.particleSize, gpu ? 0.6 : 1);
    assert.equal(snapshot.params.opacity, gpu ? 0.5 : 0.6);
    assert.equal(await page.locator("canvas").count(), 1);
  }
});

test("spark reach stays comparable over the same half second", async (t) => {
  const counts = [];
  for (const hz of [30, 60, 120]) {
    const page = await openSchool(t, "gpu");
    counts.push(await page.evaluate(async (rate) => {
      swarm.updateMousePosition({ x: 0, y: 0 });
      swarm.lure();
      for (let f = 0; f < rate / 2; f++) swarm.update(1 / rate);
      return (await swarm.readState()).pulseSign.filter((sign) => sign === 2).length;
    }, hz));
  }
  // Neighbor order and individual draws vary. A per-frame probability
  // used to produce about four times as many flashes at 120 Hz as at 30.
  assert.ok(Math.max(...counts) < 2 * Math.min(...counts), `spark counts ${counts}`);
});

test("a cascade grows and dies, a sweep causes panic, and probes restore settings", async (t) => {
  const page = await openSchool(t, "cpu");
  const original = await page.evaluate(() => swarm.getSnapshot());
  const report = await page.evaluate(() => window.harness({ count: 1200, moodSeconds: 2 }));
  assert.ok(Math.max(...report.cascadeGrowth) > report.cascadeGrowth[0]);
  assert.ok(report.cascadeDied);
  assert.ok(report.sweepPeakPanicFrac >= 0.1);
  assert.ok(report.predatorContact >= 10);
  assert.deepEqual(await page.evaluate(() => swarm.getSnapshot()), original);
});
