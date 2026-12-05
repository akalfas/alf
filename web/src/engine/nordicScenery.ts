/**
 * Infinite procedural Nordic trail background (`NordicParkScenery`).
 *
 * Why deterministic cell hashing (`hash01`) instead of storing world arrays?
 * Alf can walk arbitrarily far left or right; computing trees, mountains, grass tufts, and
 * stones on the fly from integer world-cell indices uses zero growing memory while keeping
 * every landmark in the same spot if you turn around and walk back. Thin low-contrast strokes
 * keep scenery visually behind Alf's thicker black contour.
 */
export interface SceneryUpdateInput {
  dt: number;
  simTime: number;
  dogWorldX: number;
  dogSpeedAbs: number;
  camWorldX: number;
  pointerDown: boolean;
  pointerWorldX: number;
  pointerSvgY: number;
  groundNearSvgY: number;
}

export interface SceneryRenderInput {
  ctx: CanvasRenderingContext2D;
  W: number;
  H: number;
  sc: number;
  simTime: number;
  camWorldX: number;
  dogWorldX: number;
  dogSpeedAbs: number;
  swayX: number;
  horizonY: number;
  panelGroundNearY: number;
}

interface BirdAgent {
  cellIdx: number;
  perchWorldX: number;
  worldX: number;
  heightAboveHorizonSvg: number;
  vxSvg: number;
  vySvg: number;
  facing: 1 | -1;
  state: "perched" | "flying" | "gone";
  timer: number;
  peckPhase: number;
  wingPhase: number;
}

interface ButterflyAgent {
  slot: number;
  homeWorldX: number;
  worldX: number;
  heightSvg: number;
  vxSvg: number;
  vySvg: number;
  phase: number;
  warmTint: boolean;
}

interface FloatingLeaf {
  relX: number;
  yFrac: number;
  speedX: number;
  speedY: number;
  phase: number;
  size: number;
}

/** Fast allocation-free deterministic hash in [0, 1) */
function hash01(n: number): number {
  let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b);
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35);
  x ^= x >>> 16;
  return (x >>> 0) / 4294967296;
}

export class NordicParkScenery {
  private birds: BirdAgent[] = [];
  private butterflies: ButterflyAgent[] = [];
  private leaves: FloatingLeaf[] = [];
  private readonly birdSpacingSvg = 1320;
  private readonly butterflySpacingSvg = 1580;

  /** Short impulse fired when a bird takes off near Alf (subtly perks his ears!) */
  consumeEarPerkImpulse(): number {
    const v = this.pendingEarImpulse;
    this.pendingEarImpulse = 0;
    return v;
  }
  private pendingEarImpulse = 0;

  constructor() {
    for (let i = 0; i < 6; i++) {
      this.birds.push({
        cellIdx: -999999,
        perchWorldX: 0,
        worldX: 0,
        heightAboveHorizonSvg: 0,
        vxSvg: 0,
        vySvg: 0,
        facing: 1,
        state: "perched",
        timer: 0,
        peckPhase: i * 1.7,
        wingPhase: i * 0.9,
      });
    }

    for (let i = 0; i < 4; i++) {
      this.butterflies.push({
        slot: -999999,
        homeWorldX: 0,
        worldX: 0,
        heightSvg: 120,
        vxSvg: 0,
        vySvg: 0,
        phase: i * 2.1,
        warmTint: i % 2 === 0,
      });
    }

    for (let i = 0; i < 7; i++) {
      this.leaves.push({
        relX: (hash01(i * 31 + 7) - 0.5) * 2600,
        yFrac: 0.08 + 0.78 * hash01(i * 53 + 11),
        speedX: -28 - 26 * hash01(i * 71 + 3),
        speedY: 0.028 + 0.022 * hash01(i * 97 + 19),
        phase: hash01(i * 113 + 5) * Math.PI * 2,
        size: 4.2 + 2.4 * hash01(i * 131 + 23),
      });
    }
  }

  step(inp: SceneryUpdateInput): void {
    const { dt, simTime, dogWorldX, dogSpeedAbs, camWorldX } = inp;

    // 1. Update Nordic birds (wagtails / sparrows along the trail edge)
    const centerBirdCell = Math.round(camWorldX / this.birdSpacingSvg);
    for (let s = 0; s < this.birds.length; s++) {
      const targetCell = centerBirdCell + (s - 2);
      const b = this.birds[s];

      // Re-anchor the slot to the current visible cell if it drifted too far from the camera
      if (Math.abs(b.cellIdx - targetCell) > 3) {
        this.initBirdAtCell(b, targetCell);
      }

      if (b.state === "perched") {
        const dxDog = dogWorldX - b.worldX;
        const absDist = Math.abs(dxDog);
        if (absDist < 680) {
          b.facing = dxDog >= 0 ? 1 : -1;
        }
        b.peckPhase += dt * (2.6 + hash01(b.cellIdx * 17) * 1.8);

        // Startle into flight when Alf approaches (or trots energetically nearby)!
        const startleRadius = dogSpeedAbs > 120 ? 340 : 255;
        const pointerNearBird =
          inp.pointerDown &&
          Math.abs(inp.pointerWorldX - b.worldX) < 150 &&
          inp.groundNearSvgY - inp.pointerSvgY < 210;

        if (absDist < startleRadius || pointerNearBird) {
          b.state = "flying";
          const awayDir: 1 | -1 = dxDog <= 0 ? 1 : -1;
          b.facing = awayDir;
          b.vxSvg = awayDir * (290 + 95 * hash01(b.cellIdx * 29 + 1));
          b.vySvg = 215 + 75 * hash01(b.cellIdx * 43 + 2);
          b.timer = 0;
          this.pendingEarImpulse = Math.max(this.pendingEarImpulse, 24);
        }
      } else if (b.state === "flying") {
        b.timer += dt;
        b.wingPhase += dt * 30;
        b.worldX += b.vxSvg * dt;
        b.heightAboveHorizonSvg += b.vySvg * dt;
        b.vySvg += 38 * dt; // climb smoothly toward the spruce canopy
        if (b.timer > 4.5) {
          b.state = "gone";
          b.timer = 0;
        }
      } else {
        b.timer += dt;
        // Respawn quietly only after Alf has moved well away from this perch
        if (b.timer > 9.0 && Math.abs(dogWorldX - b.perchWorldX) > 950) {
          this.initBirdAtCell(b, b.cellIdx);
        }
      }
    }

    // 2. Update butterflies (fluttering near wildflowers and curious about the handler's finger!)
    const centerBfSlot = Math.round(camWorldX / this.butterflySpacingSvg);
    for (let i = 0; i < this.butterflies.length; i++) {
      const targetSlot = centerBfSlot + (i - 1);
      const bf = this.butterflies[i];
      if (Math.abs(bf.slot - targetSlot) > 2) {
        bf.slot = targetSlot;
        bf.homeWorldX =
          targetSlot * this.butterflySpacingSvg + (hash01(targetSlot * 61 + 9) - 0.5) * 480;
        bf.worldX = bf.homeWorldX;
        bf.heightSvg = 85 + 65 * hash01(targetSlot * 83 + 4);
        bf.vxSvg = 0;
        bf.vySvg = 0;
        bf.warmTint = hash01(targetSlot * 101 + 7) > 0.35;
      }

      bf.phase += dt * 11.5;

      // Organic Lissajous target around the flower patch
      let goalX = bf.homeWorldX + 68 * Math.sin(simTime * 0.85 + i * 1.9);
      let goalH = 92 + 38 * Math.sin(simTime * 1.35 + i * 2.7);

      // Orbit curiously around the handler's hand when a finger/cursor is held nearby!
      if (inp.pointerDown) {
        const pointerH = Math.max(40, inp.groundNearSvgY - inp.pointerSvgY);
        const distPtr = Math.hypot(inp.pointerWorldX - bf.worldX, pointerH - bf.heightSvg);
        if (distPtr < 380) {
          goalX = inp.pointerWorldX + 52 * Math.cos(simTime * 2.6 + i);
          goalH = pointerH + 36 + 22 * Math.sin(simTime * 3.1 + i);
        }
      }

      // Lift gracefully above Alf's head as he passes underneath
      const distAlf = Math.abs(dogWorldX - bf.worldX);
      if (distAlf < 230) {
        goalH = Math.max(goalH, 275 + 35 * Math.sin(simTime * 3.4 + i));
      }

      bf.vxSvg += ((goalX - bf.worldX) * 3.2 - bf.vxSvg * 2.6) * dt;
      bf.vySvg += ((goalH - bf.heightSvg) * 3.6 - bf.vySvg * 2.8) * dt;
      bf.worldX += bf.vxSvg * dt;
      bf.heightSvg = Math.max(32, bf.heightSvg + bf.vySvg * dt);
    }

    // 3. Birch leaves drifting gently in the breeze
    for (let i = 0; i < this.leaves.length; i++) {
      const lf = this.leaves[i];
      lf.relX += lf.speedX * dt;
      lf.yFrac += lf.speedY * dt;
      lf.phase += dt * 2.3;
      if (lf.yFrac > 0.94 || lf.relX < -1500) {
        lf.relX = 1350 + 250 * hash01(Math.floor(simTime * 10) + i * 19);
        lf.yFrac = 0.04 + 0.25 * hash01(Math.floor(simTime * 7) + i * 37);
      }
    }
  }

  private initBirdAtCell(b: BirdAgent, cellIdx: number): void {
    b.cellIdx = cellIdx;
    const jitter = (hash01(cellIdx * 47 + 13) - 0.5) * 520;
    // Avoid exact origin 0 where Alf starts so a bird doesn't startle on frame one
    const safeOffset = cellIdx === 0 ? 460 : jitter;
    b.perchWorldX = cellIdx * this.birdSpacingSvg + safeOffset;
    b.worldX = b.perchWorldX;
    b.heightAboveHorizonSvg = 6 + 10 * hash01(cellIdx * 73 + 5);
    b.vxSvg = 0;
    b.vySvg = 0;
    b.facing = hash01(cellIdx * 19 + 3) > 0.5 ? 1 : -1;
    b.state = "perched";
    b.timer = 0;
  }

  renderBackground(inp: SceneryRenderInput): void {
    const { ctx, W, H, sc, simTime, camWorldX, dogWorldX, dogSpeedAbs, swayX, horizonY } = inp;

    // 0. Warm Nordic paper sky + pale morning sun
    const skyGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
    skyGrad.addColorStop(0, "#F8F5EC");
    skyGrad.addColorStop(0.68, "#F3EEE1");
    skyGrad.addColorStop(1, "#ECE5D5");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, W, horizonY + 2);

    const sunR = Math.max(20, Math.min(44, 0.085 * horizonY));
    const sunX = ((0.76 * W - camWorldX * sc * 0.015) % (W + 240) + (W + 240)) % (W + 240) - 120;
    const sunY = Math.max(sunR + 18, 0.22 * horizonY);
    ctx.save();
    ctx.fillStyle = "#FCF9F2";
    ctx.strokeStyle = "rgba(196, 186, 168, 0.65)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.arc(sunX, sunY, sunR, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // 1. Minimalist fine-ink clouds (0.05 parallax + slow drift)
    this.drawClouds(ctx, W, horizonY, sc, simTime, camWorldX, swayX);

    // 2. Distant fjord / Nordic mountain ridges (0.14 parallax)
    this.drawMountainRidge(ctx, W, horizonY, sc, camWorldX, swayX);

    // 3. Midground hills + Nordic spruce and birch groves (0.38 parallax)
    this.drawMidgroundHillsAndForest(ctx, W, horizonY, sc, simTime, camWorldX, swayX);

    // 4. Natural park trail + grass verge, stones, wildflowers, and wooden distance posts (1.0 parallax)
    this.drawTrailGroundAndVerge(
      ctx,
      W,
      H,
      sc,
      simTime,
      camWorldX,
      dogWorldX,
      dogSpeedAbs,
      swayX,
      horizonY,
      inp.panelGroundNearY
    );

    // 5. Reactive birds and butterflies in the trail plane
    this.drawBirds(ctx, W, sc, simTime, camWorldX, swayX, horizonY);
    this.drawButterflies(ctx, W, sc, camWorldX, swayX, inp.panelGroundNearY);
  }

  /** Subtle leaves floating in the foreground without cluttering Alf's silhouette */
  renderForegroundWhisper(inp: SceneryRenderInput): void {
    const { ctx, W, H, sc, simTime } = inp;
    ctx.save();
    ctx.strokeStyle = "rgba(112, 102, 88, 0.52)";
    ctx.fillStyle = "rgba(232, 214, 184, 0.62)";
    ctx.lineWidth = 1.0;

    for (let i = 0; i < this.leaves.length; i++) {
      const lf = this.leaves[i];
      const lx = 0.5 * W + lf.relX * sc + 16 * Math.sin(lf.phase);
      const ly = lf.yFrac * H;
      if (lx < -20 || lx > W + 20 || ly < -20 || ly > H + 20) continue;

      const s = lf.size * Math.max(0.65, Math.min(1.15, sc * 1.6));
      const ang = 0.45 * Math.sin(lf.phase * 1.3 + simTime * 0.6) - 0.35;
      ctx.save();
      ctx.translate(lx, ly);
      ctx.rotate(ang);
      ctx.beginPath();
      ctx.moveTo(-s, 0);
      ctx.quadraticCurveTo(0, -s * 0.68, s, 0);
      ctx.quadraticCurveTo(0, s * 0.68, -s, 0);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();
  }

  private drawClouds(
    ctx: CanvasRenderingContext2D,
    W: number,
    horizonY: number,
    sc: number,
    simTime: number,
    camWorldX: number,
    swayX: number
  ): void {
    if (horizonY < 70) return;
    const cloudStepPx = Math.max(260, 520 * sc);
    const shift = -(camWorldX * sc * 0.05) - simTime * 7.5 + swayX * 0.15;
    const c0 = Math.floor((-220 - shift) / cloudStepPx);
    const c1 = Math.ceil((W + 220 - shift) / cloudStepPx);

    ctx.save();
    ctx.fillStyle = "rgba(252, 250, 244, 0.84)";
    ctx.strokeStyle = "rgba(182, 173, 158, 0.62)";
    ctx.lineWidth = 1.15;

    for (let c = c0; c <= c1; c++) {
      if (hash01(c * 23 + 5) < 0.28) continue;
      const cx = c * cloudStepPx + shift + (hash01(c * 41 + 9) - 0.5) * cloudStepPx * 0.42;
      const cy = (0.16 + 0.26 * hash01(c * 67 + 3)) * horizonY;
      const cw = (54 + 42 * hash01(c * 89 + 17)) * Math.max(0.72, sc * 1.45);
      const ch = cw * 0.29;

      ctx.beginPath();
      ctx.moveTo(cx - cw * 0.5, cy);
      ctx.lineTo(cx + cw * 0.5, cy);
      ctx.bezierCurveTo(cx + cw * 0.54, cy - ch * 0.65, cx + cw * 0.26, cy - ch * 0.9, cx + cw * 0.12, cy - ch * 0.62);
      ctx.bezierCurveTo(cx + cw * 0.02, cy - ch * 1.25, cx - cw * 0.28, cy - ch * 1.15, cx - cw * 0.32, cy - ch * 0.55);
      ctx.bezierCurveTo(cx - cw * 0.48, cy - ch * 0.68, cx - cw * 0.56, cy - ch * 0.28, cx - cw * 0.5, cy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // Small distant V-flock of 3 birds in the sky
    const flockCycle = W + 320;
    const fx = (((simTime * 16 - camWorldX * sc * 0.07) % flockCycle) + flockCycle) % flockCycle - 160;
    const fy = 0.24 * horizonY + 6 * Math.sin(simTime * 0.7);
    ctx.strokeStyle = "rgba(130, 122, 108, 0.58)";
    ctx.lineWidth = 1.15;
    for (let b = 0; b < 3; b++) {
      const bx = fx - b * 14;
      const by = fy + (b === 1 ? -6 : b * 3);
      const flap = 2.6 * Math.sin(simTime * 5.2 + b * 1.1);
      ctx.beginPath();
      ctx.moveTo(bx - 5, by - flap);
      ctx.quadraticCurveTo(bx - 2, by - 3, bx, by);
      ctx.quadraticCurveTo(bx + 2, by - 3, bx + 5, by - flap);
      ctx.stroke();
    }
    ctx.restore();
  }

  private mountainHeightAt(worldScaledX: number, ridgeUnit: number): number {
    return (
      ridgeUnit *
      (0.56 +
        0.25 * Math.sin(worldScaledX * 0.0042 + 0.7) +
        0.13 * Math.sin(worldScaledX * 0.0095 + 2.4) +
        0.06 * Math.cos(worldScaledX * 0.0185 + 1.1))
    );
  }

  private drawMountainRidge(
    ctx: CanvasRenderingContext2D,
    W: number,
    horizonY: number,
    sc: number,
    camWorldX: number,
    swayX: number
  ): void {
    const ridgeUnit = Math.max(68, Math.min(195, 0.48 * horizonY));
    const parallaxShift = camWorldX * sc * 0.14 - swayX * 0.25;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(-4, horizonY);
    const stepX = 12;
    for (let x = -4; x <= W + stepX; x += stepX) {
      const wx = x + parallaxShift;
      const h = this.mountainHeightAt(wx, ridgeUnit);
      ctx.lineTo(x, horizonY - h);
    }
    ctx.lineTo(W + 4, horizonY);
    ctx.closePath();
    ctx.fillStyle = "#EAE3D3";
    ctx.fill();

    // Delicate ink outline along the fjord ridge
    ctx.beginPath();
    for (let x = -4; x <= W + stepX; x += stepX) {
      const wx = x + parallaxShift;
      const h = this.mountainHeightAt(wx, ridgeUnit);
      if (x === -4) ctx.moveTo(x, horizonY - h);
      else ctx.lineTo(x, horizonY - h);
    }
    ctx.strokeStyle = "rgba(166, 157, 140, 0.72)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  }

  private midHillHeightAt(wx: number, hillUnit: number): number {
    return (
      hillUnit *
      (0.46 +
        0.28 * Math.sin(wx * 0.0058 + 1.9) +
        0.16 * Math.cos(wx * 0.0124 + 0.5))
    );
  }

  private drawMidgroundHillsAndForest(
    ctx: CanvasRenderingContext2D,
    W: number,
    horizonY: number,
    sc: number,
    simTime: number,
    camWorldX: number,
    swayX: number
  ): void {
    const hillUnit = Math.max(36, Math.min(105, 0.24 * horizonY));
    const pShift = camWorldX * sc * 0.38 - swayX * 0.45;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(-4, horizonY);
    const stepX = 12;
    for (let x = -4; x <= W + stepX; x += stepX) {
      const wx = x + pShift;
      ctx.lineTo(x, horizonY - this.midHillHeightAt(wx, hillUnit));
    }
    ctx.lineTo(W + 4, horizonY);
    ctx.closePath();
    ctx.fillStyle = "#DFD6C3";
    ctx.fill();

    ctx.beginPath();
    for (let x = -4; x <= W + stepX; x += stepX) {
      const wx = x + pShift;
      const y = horizonY - this.midHillHeightAt(wx, hillUnit);
      if (x === -4) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = "rgba(144, 135, 120, 0.75)";
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // Clusters of Nordic spruces, birches, and an occasional small hillside cabin
    const cellPx = Math.max(78, 148 * sc);
    const k0 = Math.floor((-120 + pShift) / cellPx) - 1;
    const k1 = Math.ceil((W + 120 + pShift) / cellPx) + 1;

    for (let k = k0; k <= k1; k++) {
      const r0 = hash01(k * 37 + 11);
      if (r0 < 0.24) continue; // airy spacing between tree clusters!

      const wxCenter = (k + 0.18 + 0.64 * hash01(k * 59 + 3)) * cellPx;
      const sx = wxCenter - pShift;
      if (sx < -90 || sx > W + 90) continue;

      const baseHillY = horizonY - this.midHillHeightAt(wxCenter, hillUnit) + 3 * sc;
      const breeze = Math.sin(simTime * 1.45 + k * 0.9) * 2.4 * sc;

      // Place a small distant wooden Nordic cabin every ~11 cells
      if (k % 11 === 0) {
        this.drawNordicCabin(ctx, sx, baseHillY + 2, sc);
        continue;
      }

      if (r0 > 0.78) {
        this.drawBirchTree(ctx, sx, baseHillY, sc, breeze, k);
      } else {
        const tall = (0.78 + 0.46 * hash01(k * 97 + 7)) * Math.max(38, 86 * sc);
        this.drawNordicSpruce(ctx, sx, baseHillY, tall, breeze);
        // Smaller companion spruce beside it for natural composition
        if (hash01(k * 113 + 21) > 0.46) {
          const dx2 = (hash01(k * 131 + 5) > 0.5 ? 1 : -1) * (18 + 12 * sc);
          this.drawNordicSpruce(ctx, sx + dx2, baseHillY + 2, tall * 0.72, breeze * 0.8);
        }
      }
    }

    ctx.restore();
  }

  private drawNordicSpruce(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    h: number,
    tipSway: number
  ): void {
    const w = h * 0.35;
    ctx.save();
    ctx.strokeStyle = "#6B6356";
    ctx.lineWidth = 1.25;

    // Short trunk at the base (beneath the canopy so it doesn't cut across the needles)
    ctx.fillStyle = "#C9BDA8";
    ctx.beginPath();
    ctx.rect(x - Math.max(1.6, w * 0.1), baseY - h * 0.16, Math.max(3.2, w * 0.2), h * 0.17);
    ctx.fill();
    ctx.stroke();

    // Draw bottom-to-top with warm opaque fill so upper tiers cleanly overlap lower tiers!
    ctx.fillStyle = "#D8CEBA";
    const tiers = [
      { yBot: 0.13, yTop: 0.54, wf: 1.0, sw: 0.32 },
      { yBot: 0.40, yTop: 0.79, wf: 0.76, sw: 0.66 },
      { yBot: 0.64, yTop: 1.0, wf: 0.52, sw: 1.0 },
    ];

    for (const t of tiers) {
      const yb = baseY - h * t.yBot;
      const yt = baseY - h * t.yTop;
      const hw = w * t.wf;
      const sxTop = x + tipSway * t.sw;
      const sxBot = x + tipSway * (t.sw * 0.4);

      ctx.beginPath();
      ctx.moveTo(sxTop, yt);
      ctx.quadraticCurveTo(sxBot + hw * 0.42, (yt + yb) * 0.53, sxBot + hw, yb);
      ctx.quadraticCurveTo(sxBot, yb + h * 0.035, sxBot - hw, yb);
      ctx.quadraticCurveTo(sxBot - hw * 0.42, (yt + yb) * 0.53, sxTop, yt);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawBirchTree(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    sc: number,
    breeze: number,
    seed: number
  ): void {
    const h = (0.85 + 0.3 * hash01(seed * 17)) * Math.max(46, 92 * sc);
    const topX = x + breeze;
    const topY = baseY - h;
    const r = h * 0.25;

    ctx.save();
    // Cream-white Nordic birch trunk drawn beneath the crown
    const trunkW = Math.max(2.6, 4.6 * sc);
    ctx.strokeStyle = "#F6F2E7";
    ctx.lineWidth = trunkW;
    ctx.beginPath();
    ctx.moveTo(x, baseY + 2);
    ctx.quadraticCurveTo(x + breeze * 0.35, baseY - h * 0.45, topX, topY + r * 1.05);
    ctx.stroke();

    ctx.strokeStyle = "#62594D";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(x - trunkW * 0.42, baseY + 2);
    ctx.quadraticCurveTo(
      x - trunkW * 0.42 + breeze * 0.35,
      baseY - h * 0.45,
      topX - trunkW * 0.28,
      topY + r * 1.05
    );
    ctx.moveTo(x + trunkW * 0.42, baseY + 2);
    ctx.quadraticCurveTo(
      x + trunkW * 0.42 + breeze * 0.35,
      baseY - h * 0.45,
      topX + trunkW * 0.28,
      topY + r * 1.05
    );
    // Characteristic dark bark markings on the birch trunk
    for (const frac of [0.24, 0.44, 0.62]) {
      const by = baseY - h * frac;
      const bx = x + breeze * frac * 0.4;
      ctx.moveTo(bx - trunkW * 0.38, by);
      ctx.lineTo(bx + trunkW * 0.18, by);
    }
    ctx.stroke();

    // Single continuous-contour crown (no overlapping circles with internal seams!)
    const cy = topY + r * 0.95;
    ctx.fillStyle = "#E8E0CD";
    ctx.strokeStyle = "#6B6356";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(topX - r * 1.05, cy + r * 0.35);
    ctx.bezierCurveTo(topX - r * 1.28, cy - r * 0.25, topX - r * 0.78, cy - r * 0.92, topX - r * 0.2, cy - r * 0.85);
    ctx.bezierCurveTo(topX + r * 0.15, cy - r * 1.18, topX + r * 0.82, cy - r * 0.95, topX + r * 0.98, cy - r * 0.32);
    ctx.bezierCurveTo(topX + r * 1.28, cy + r * 0.18, topX + r * 0.92, cy + r * 0.72, topX + r * 0.32, cy + r * 0.68);
    ctx.bezierCurveTo(topX - r * 0.15, cy + r * 0.82, topX - r * 0.88, cy + r * 0.75, topX - r * 1.05, cy + r * 0.35);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  private drawNordicCabin(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    sc: number
  ): void {
    const u = Math.max(0.52, sc * 1.15);
    const w = 34 * u;
    const h = 20 * u;
    const roofH = 14 * u;

    ctx.save();
    ctx.fillStyle = "#DFC9B4";
    ctx.strokeStyle = "rgba(104, 94, 82, 0.85)";
    ctx.lineWidth = 1.25;

    // Cabin walls
    ctx.beginPath();
    ctx.rect(x - w * 0.5, baseY - h, w, h);
    ctx.fill();
    ctx.stroke();

    // Gabled roof
    ctx.fillStyle = "#C7BEA9";
    ctx.beginPath();
    ctx.moveTo(x - w * 0.62, baseY - h + 1);
    ctx.lineTo(x, baseY - h - roofH);
    ctx.lineTo(x + w * 0.62, baseY - h + 1);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Softly lit warm window
    ctx.fillStyle = "#FBF3DC";
    ctx.beginPath();
    ctx.rect(x - 4.5 * u, baseY - h * 0.68, 9 * u, 7.5 * u);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  private drawTrailGroundAndVerge(
    ctx: CanvasRenderingContext2D,
    W: number,
    H: number,
    sc: number,
    simTime: number,
    camWorldX: number,
    dogWorldX: number,
    dogSpeedAbs: number,
    swayX: number,
    horizonY: number,
    panelGroundNearY: number
  ): void {
    // Natural packed-earth and Nordic sand trail
    const floorGrad = ctx.createLinearGradient(0, horizonY, 0, H);
    floorGrad.addColorStop(0, "#DED6C3");
    floorGrad.addColorStop(0.22, "#E4DDD0");
    floorGrad.addColorStop(0.75, "#DBD2C1");
    floorGrad.addColorStop(1, "#CFC5B2");
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, horizonY, W, H - horizonY);

    // Subtle grass strip along the far edge of the trail
    ctx.fillStyle = "rgba(206, 201, 178, 0.55)";
    ctx.fillRect(0, horizonY - 2, W, Math.max(5, 11 * sc));

    ctx.strokeStyle = "rgba(156, 146, 130, 0.85)";
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    ctx.moveTo(0, horizonY);
    ctx.lineTo(W, horizonY);
    ctx.stroke();

    const worldToScreenX = (wx: number) => 0.5 * W + (wx - camWorldX) * sc + swayX;

    // 1. Pebbles and organic ground texture on the trail (replaces cold concrete gridlines!)
    const pebbleStepSvg = 145;
    const p0 = Math.floor((camWorldX - (0.65 * W) / sc) / pebbleStepSvg) - 1;
    const p1 = Math.ceil((camWorldX + (0.65 * W) / sc) / pebbleStepSvg) + 1;

    ctx.save();
    for (let p = p0; p <= p1; p++) {
      const wx = p * pebbleStepSvg + (hash01(p * 29 + 7) - 0.5) * 95;
      const sx = worldToScreenX(wx);
      if (sx < -40 || sx > W + 40) continue;

      const depthFrac = 0.14 + 0.78 * hash01(p * 53 + 13);
      const sy = horizonY + depthFrac * (H - horizonY);
      const rw = (3.5 + 6.5 * hash01(p * 79 + 3)) * sc * (0.75 + 0.5 * depthFrac);
      const rh = rw * 0.36;

      ctx.fillStyle = hash01(p * 97) > 0.5 ? "rgba(196, 187, 170, 0.62)" : "rgba(244, 239, 228, 0.55)";
      ctx.strokeStyle = "rgba(150, 140, 124, 0.48)";
      ctx.lineWidth = 0.95;
      ctx.beginPath();
      ctx.ellipse(sx, sy, rw, rh, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();

    // 2. Nordic grass tufts, mossy boulders, wildflowers, and wooden posts along the trail verge
    const tuftStepSvg = 165;
    const t0 = Math.floor((camWorldX - (0.65 * W) / sc) / tuftStepSvg) - 1;
    const t1 = Math.ceil((camWorldX + (0.65 * W) / sc) / tuftStepSvg) + 1;

    ctx.save();
    for (let t = t0; t <= t1; t++) {
      const wx = t * tuftStepSvg + (hash01(t * 43 + 19) - 0.5) * 70;
      const sx = worldToScreenX(wx);
      if (sx < -60 || sx > W + 60) continue;

      // Rustic wooden distance posts every ~4 meters (skip t === 0 so none sits under Alf's belly at start!)
      if (t !== 0 && t % 10 === 0) {
        const meters = Math.abs((t / 10) * 4);
        this.drawWoodenTrailPost(ctx, sx, horizonY + 3 * sc, sc, `${meters}m`);
      }

      // Rounded Nordic boulder roughly every ~6 segments
      if (hash01(t * 67 + 29) > 0.82) {
        this.drawNordicBoulder(ctx, sx + 14 * sc, horizonY + 4 * sc, sc, t);
      }

      // Grass tuft swaying in the wind AND bending physically as Alf brushes past!
      if (hash01(t * 31 + 5) > 0.26) {
        const dxAlf = wx - dogWorldX;
        const prox = Math.max(0, 1 - Math.abs(dxAlf) / 195);
        const wakeBend =
          prox *
          prox *
          (dxAlf >= 0 ? 1 : -1) *
          (7 + 0.045 * dogSpeedAbs + 5 * Math.sin(simTime * 14));
        const windBend = 2.8 * Math.sin(simTime * 1.9 + t * 0.85);
        const totalBendPx = (windBend + wakeBend) * sc;

        this.drawGrassTuftAndFlower(
          ctx,
          sx,
          horizonY + 2 * sc,
          sc,
          totalBendPx,
          t,
          hash01(t * 89 + 11) > 0.66
        );
      }
    }

    // Sparse foreground grass blades along the bottom edge (below Alf's paw level: > panelGroundNearY + 18*sc)
    const fgStepSvg = 520;
    const f0 = Math.floor((camWorldX - (0.65 * W) / sc) / fgStepSvg) - 1;
    const f1 = Math.ceil((camWorldX + (0.65 * W) / sc) / fgStepSvg) + 1;
    const fgBaseY = Math.min(H - 2, panelGroundNearY + 36 * sc);
    if (fgBaseY < H + 4) {
      for (let f = f0; f <= f1; f++) {
        if (hash01(f * 71 + 17) < 0.35) continue;
        const wx = f * fgStepSvg + (hash01(f * 37 + 9) - 0.5) * 190;
        const sx = worldToScreenX(wx);
        if (sx < -40 || sx > W + 40) continue;
        const bend = 3.5 * Math.sin(simTime * 1.7 + f) * sc;
        this.drawGrassTuftAndFlower(ctx, sx, fgBaseY, sc * 0.9, bend, f + 300, false);
      }
    }
    ctx.restore();
  }

  private drawWoodenTrailPost(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    sc: number,
    label: string
  ): void {
    const u = Math.max(0.62, sc * 1.28);
    const pw = 9 * u;
    const ph = 30 * u;

    ctx.save();
    // Small ground shadow at the base of the post
    ctx.fillStyle = "rgba(140, 130, 114, 0.36)";
    ctx.beginPath();
    ctx.ellipse(x, baseY + 1, pw * 1.1, 2.5 * u, 0, 0, Math.PI * 2);
    ctx.fill();

    // Chamfered hewn wooden post
    ctx.fillStyle = "#E5D5BE";
    ctx.strokeStyle = "rgba(96, 86, 74, 0.85)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(x - pw * 0.5, baseY);
    ctx.lineTo(x - pw * 0.5, baseY - ph + 4 * u);
    ctx.lineTo(x, baseY - ph);
    ctx.lineTo(x + pw * 0.5, baseY - ph + 4 * u);
    ctx.lineTo(x + pw * 0.5, baseY);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Subtle horizontal distance plaque
    const signW = 28 * u;
    const signH = 12 * u;
    const signY = baseY - ph * 0.72;
    ctx.fillStyle = "#F5EFE2";
    ctx.beginPath();
    ctx.roundRect(x - signW * 0.5, signY - signH * 0.5, signW, signH, 2.5 * u);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "rgba(92, 83, 71, 0.88)";
    ctx.font = `600 ${Math.max(8, Math.round(8.5 * u))}px "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x, signY + 0.5);
    ctx.restore();
  }

  private drawNordicBoulder(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    sc: number,
    seed: number
  ): void {
    const rw = (16 + 12 * hash01(seed * 19 + 3)) * sc;
    const rh = rw * (0.52 + 0.14 * hash01(seed * 29 + 7));

    ctx.save();
    ctx.fillStyle = "#E4DDD0";
    ctx.strokeStyle = "rgba(112, 103, 90, 0.8)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(x - rw, baseY);
    ctx.bezierCurveTo(x - rw * 0.95, baseY - rh * 0.95, x - rw * 0.25, baseY - rh * 1.12, x + rw * 0.15, baseY - rh);
    ctx.bezierCurveTo(x + rw * 0.72, baseY - rh * 0.86, x + rw * 1.02, baseY - rh * 0.42, x + rw, baseY);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Fine shading contour line on the rock
    ctx.strokeStyle = "rgba(148, 139, 124, 0.55)";
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(x - rw * 0.35, baseY - rh * 0.35);
    ctx.quadraticCurveTo(x + rw * 0.15, baseY - rh * 0.45, x + rw * 0.52, baseY - rh * 0.2);
    ctx.stroke();
    ctx.restore();
  }

  private drawGrassTuftAndFlower(
    ctx: CanvasRenderingContext2D,
    x: number,
    baseY: number,
    sc: number,
    bendPx: number,
    seed: number,
    withFlower: boolean
  ): void {
    const h = (12 + 9 * hash01(seed * 23 + 1)) * sc;
    ctx.strokeStyle = "rgba(110, 108, 88, 0.78)";
    ctx.lineWidth = 1.2;

    const blades = [-0.65, -0.15, 0.45];
    for (let i = 0; i < blades.length; i++) {
      const spread = blades[i] * h * 0.55;
      const bh = h * (i === 1 ? 1.08 : 0.86);
      ctx.beginPath();
      ctx.moveTo(x + blades[i] * 3 * sc, baseY);
      ctx.quadraticCurveTo(x + spread * 0.4 + bendPx * 0.45, baseY - bh * 0.55, x + spread + bendPx, baseY - bh);
      ctx.stroke();
    }

    if (withFlower) {
      const fx = x + bendPx * 1.05 + 2 * sc;
      const fy = baseY - h * 1.15;
      ctx.beginPath();
      ctx.moveTo(x, baseY);
      ctx.quadraticCurveTo(x + bendPx * 0.5, baseY - h * 0.6, fx, fy);
      ctx.stroke();

      const r = Math.max(2.2, 3.4 * sc);
      ctx.fillStyle = seed % 2 === 0 ? "#FBF8F0" : "#E6A26E";
      ctx.strokeStyle = "rgba(102, 92, 78, 0.82)";
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.arc(fx, fy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  private drawBirds(
    ctx: CanvasRenderingContext2D,
    W: number,
    sc: number,
    simTime: number,
    camWorldX: number,
    swayX: number,
    horizonY: number
  ): void {
    ctx.save();
    for (const b of this.birds) {
      if (b.state === "gone") continue;
      const sx = 0.5 * W + (b.worldX - camWorldX) * sc + swayX;
      const sy = horizonY - b.heightAboveHorizonSvg * sc;
      if (sx < -60 || sx > W + 60 || sy < -60) continue;

      const u = Math.max(0.68, sc * 1.38);
      ctx.save();
      ctx.translate(sx, sy);
      ctx.scale(b.facing, 1);

      if (b.state === "perched") {
        const peck = Math.max(0, Math.sin(b.peckPhase)) > 0.86 ? 0.28 : 0;
        const bobY = Math.abs(Math.sin(simTime * 2.2 + b.cellIdx)) > 0.96 ? -2.5 * u : 0;
        ctx.translate(0, bobY);
        ctx.rotate(peck);

        // Slender legs
        ctx.strokeStyle = "#4A443D";
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(-1.5 * u, 0);
        ctx.lineTo(-1.5 * u, 5.5 * u);
        ctx.moveTo(1.8 * u, 0);
        ctx.lineTo(2.2 * u, 5.5 * u);
        ctx.stroke();

        // Raised wagtail tail
        ctx.beginPath();
        ctx.moveTo(-5 * u, -1 * u);
        ctx.lineTo(-13 * u, -5.5 * u);
        ctx.stroke();

        // Rounded cream-white body + ink outline
        ctx.fillStyle = "#F8F5EC";
        ctx.strokeStyle = "#35312C";
        ctx.lineWidth = 1.35;
        ctx.beginPath();
        ctx.ellipse(0, -2.2 * u, 6.8 * u, 4.4 * u, -0.18, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Head + beak + eye
        ctx.beginPath();
        ctx.arc(5.5 * u, -5.6 * u, 3.3 * u, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#35312C";
        ctx.beginPath();
        ctx.moveTo(8.5 * u, -6.2 * u);
        ctx.lineTo(12.2 * u, -5.2 * u);
        ctx.lineTo(8.5 * u, -4.4 * u);
        ctx.closePath();
        ctx.fill();

        ctx.beginPath();
        ctx.arc(6.3 * u, -6.1 * u, 0.9 * u, 0, Math.PI * 2);
        ctx.fill();
      } else {
        // Bird in active flight with flapping wings!
        const pitch = -0.26;
        ctx.rotate(pitch);
        const wingY = Math.sin(b.wingPhase) * 8.5 * u;

        ctx.fillStyle = "#F8F5EC";
        ctx.strokeStyle = "#35312C";
        ctx.lineWidth = 1.35;

        // Far wing
        ctx.beginPath();
        ctx.moveTo(-1 * u, -1 * u);
        ctx.quadraticCurveTo(-4 * u, -wingY * 0.9 - 3 * u, -8 * u, -wingY);
        ctx.stroke();

        // Streamlined body
        ctx.beginPath();
        ctx.ellipse(0, 0, 7.2 * u, 3.4 * u, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Near wing
        ctx.beginPath();
        ctx.moveTo(1 * u, -0.5 * u);
        ctx.quadraticCurveTo(-2 * u, -wingY - 4 * u, -6.5 * u, -wingY * 1.15);
        ctx.quadraticCurveTo(-1 * u, -1.5 * u, 2.5 * u, 0.5 * u);
        ctx.fill();
        ctx.stroke();

        // Beak
        ctx.fillStyle = "#35312C";
        ctx.beginPath();
        ctx.moveTo(6.8 * u, -1 * u);
        ctx.lineTo(10.5 * u, 0);
        ctx.lineTo(6.8 * u, 1 * u);
        ctx.closePath();
        ctx.fill();
      }

      ctx.restore();
    }
    ctx.restore();
  }

  private drawButterflies(
    ctx: CanvasRenderingContext2D,
    W: number,
    sc: number,
    camWorldX: number,
    swayX: number,
    panelGroundNearY: number
  ): void {
    ctx.save();
    for (const bf of this.butterflies) {
      const sx = 0.5 * W + (bf.worldX - camWorldX) * sc + swayX;
      const sy = panelGroundNearY - bf.heightSvg * sc;
      if (sx < -40 || sx > W + 40 || sy < -40) continue;

      const u = Math.max(0.65, sc * 1.3);
      const flap = 0.25 + 0.75 * Math.abs(Math.sin(bf.phase));
      const tilt = Math.max(-0.45, Math.min(0.45, bf.vxSvg * 0.0022));

      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(tilt);

      ctx.fillStyle = bf.warmTint ? "rgba(235, 168, 112, 0.88)" : "rgba(252, 249, 240, 0.92)";
      ctx.strokeStyle = "rgba(62, 56, 48, 0.82)";
      ctx.lineWidth = 1.1;

      // Left + right wings in gentle flutter
      for (const side of [-1, 1]) {
        const wSpan = side * 6.4 * u * flap;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.bezierCurveTo(wSpan * 0.9, -6.2 * u, wSpan * 1.25, -1.2 * u, 0, 1.5 * u);
        ctx.fill();
        ctx.stroke();
      }

      // Fine ink body
      ctx.strokeStyle = "#35312C";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(0, -2.5 * u);
      ctx.lineTo(0, 2.8 * u);
      ctx.stroke();

      ctx.restore();
    }
    ctx.restore();
  }
}
