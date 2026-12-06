import { useEffect, useRef, useState } from "react";
import { AlfInteractiveEngine, RawRigBundle } from "../engine/alfEngine";
import { StoryLang } from "./StoryWidgets";

/**
 * Visual Card #1 (Chapter 1): Proportional comparison of real production network transfer
 * on `alf.cotlacot.ro` (~320 KB for the entire animated stage vs. ~4 MB background voice preload).
 */
export function NetworkWeightWidget({ lang = "ro" }: { lang?: StoryLang }) {
  const isEn = lang === "en";

  return (
    <figure className="story-lab-card">
      <div className="story-lab-header">
        <span className="story-lab-kicker">
          {isEn ? "Measured on live site · 01" : "Măsurat pe site-ul live · 01"}
        </span>
        <strong>
          {isEn
            ? "What actually crossed the wire on page open (320 KB vs. 4 MB)"
            : "Ce pleca efectiv pe rețea la deschiderea paginii (320 KB vs. 4 MB)"}
        </strong>
      </div>

      <div className="review-bars-wrap">
        <div className="review-bar-row">
          <div className="review-bar-top">
            <span className="review-bar-label">
              {isEn
                ? "Entire page with Alf alive on the trail (code, fonts, 24 bones, walk)"
                : "Toată pagina cu Alf viu pe cărare (cod, fonturi, 24 de oase, mers)"}
            </span>
            <span className="review-bar-num">322 KB</span>
          </div>
          <div className="review-bar-track" aria-hidden="true">
            <div className="review-bar-fill is-stage" style={{ width: "8%" }} />
          </div>
        </div>

        <div className="review-bar-row">
          <div className="review-bar-top">
            <span className="review-bar-label">
              {isEn
                ? "Voice engine started in the background 0.4 s later (model + WebAssembly)"
                : "Motorul de voce pornit în fundal după 0,4 s (modelul + WebAssembly)"}
            </span>
            <span className="review-bar-num is-accent">
              {isEn ? "4,022 KB (12.5×)" : "4.022 KB (12,5×)"}
            </span>
          </div>
          <div className="review-bar-track" aria-hidden="true">
            <div className="review-bar-fill is-voice" style={{ width: "100%" }} />
          </div>
        </div>
      </div>

      <figcaption className="story-caption">
        {isEn
          ? "Keeping the background warm-up makes the first tap on the microphone respond right away on iPhones, so the fix belonged in the documentation rather than slowing down the button."
          : "Pre-încălzirea din fundal face ca microfonul să răspundă pe loc pe iPhone la prima atingere, așa că locul potrivit pentru reparație a fost în documentație, fără să încetinesc butonul."}
      </figcaption>
    </figure>
  );
}

/**
 * Interactive Card #2 (Chapter 3): Alf cycling gently between Sit and Lie down at real phone
 * scale vs. a 4.5x vector magnifier over his front paws, showing why a 4-pixel quarter-second
 * quirk is invisible to the naked eye and not worth risking a natural walk to "fix".
 */
export function FourPixelPawWidget({
  bundle,
  lang = "ro",
}: {
  bundle: RawRigBundle | null;
  lang?: StoryLang;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const zoomModeRef = useRef<"real" | "magnify">("real");
  const [zoomMode, setZoomMode] = useState<"real" | "magnify">("real");
  const isEn = lang === "en";

  useEffect(() => {
    zoomModeRef.current = zoomMode;
  }, [zoomMode]);

  useEffect(() => {
    if (!bundle) return;
    const eng = new AlfInteractiveEngine(bundle);
    eng.showXRay = false;
    eng.onboardingEnabled = false;
    eng.lang = lang;
    eng.springIntensity = 1.0;
    eng.haptics.enabled = false;
    eng.issueCommand("sezi", true, false, false);

    let raf = 0;
    let running = false;
    let inViewport = typeof IntersectionObserver === "undefined";
    let last = performance.now();
    let cycleTimer = 0;
    let nextPose: "culcat" | "sezi" = "culcat";
    let smoothZoom = 1.0;

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    const drawFrame = (dt: number) => {
      const canvas = canvasRef.current;
      const box = boxRef.current;
      if (!canvas || !box) return;

      cycleTimer += dt;
      if (!prefersReducedMotion && cycleTimer >= 1.85) {
        cycleTimer = 0;
        eng.issueCommand(nextPose, false, false, false);
        nextPose = nextPose === "culcat" ? "sezi" : "culcat";
      }

      eng.step(dt);

      const targetZoom = zoomModeRef.current === "magnify" ? 4.35 : 1.0;
      const alpha = prefersReducedMotion ? 1.0 : 1 - Math.exp(-dt * 9.0);
      smoothZoom += (targetZoom - smoothZoom) * alpha;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = box.clientWidth;
      const ch = box.clientHeight;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const isPortrait = cw < ch * 0.92;
      const charHeight = Math.max(bundle.charHeightSvg, 400);
      const baseScale = isPortrait
        ? Math.min((0.46 * ch) / charHeight, (0.64 * cw) / 700)
        : Math.min((0.52 * ch) / charHeight, (0.40 * cw) / 700);
      const groundY = (isPortrait ? 0.70 : 0.855) * ch;
      // Front paws sit ahead of center (around xSvg ~ 655 when facing right)
      const pawFocusX = 0.5 * cw + (660 - 485) * baseScale;
      const pawFocusY = groundY - 12 * baseScale;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cw, ch);

      ctx.save();
      if (smoothZoom > 1.01) {
        const t = (smoothZoom - 1.0) / 3.35;
        const focusTargetX = cw * 0.5;
        const focusTargetY = ch * 0.66;
        ctx.translate(
          focusTargetX * t + pawFocusX * (1 - t),
          focusTargetY * t + pawFocusY * (1 - t)
        );
        ctx.scale(smoothZoom, smoothZoom);
        ctx.translate(-pawFocusX, -pawFocusY);
      }
      eng.renderToCanvas(ctx, cw, ch);
      ctx.restore();

      ctx.restore();
    };

    const tick = (now: number) => {
      if (!running) return;
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      drawFrame(dt);
      raf = requestAnimationFrame(tick);
    };

    const syncRunState = () => {
      const shouldRun = inViewport && !document.hidden;
      if (shouldRun && !running) {
        running = true;
        last = performance.now();
        raf = requestAnimationFrame(tick);
      } else if (!shouldRun && running) {
        running = false;
        cancelAnimationFrame(raf);
      }
    };

    drawFrame(1 / 60);

    const boxEl = boxRef.current;
    const observer =
      boxEl && typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              const entry = entries[0];
              if (!entry) return;
              inViewport = entry.isIntersecting;
              syncRunState();
            },
            { rootMargin: "140px 0px" }
          )
        : null;
    if (observer && boxEl) observer.observe(boxEl);

    document.addEventListener("visibilitychange", syncRunState);
    syncRunState();

    return () => {
      running = false;
      cancelAnimationFrame(raf);
      observer?.disconnect();
      document.removeEventListener("visibilitychange", syncRunState);
    };
  }, [bundle, isEn, lang]);

  return (
    <figure className="story-lab-card">
      <div className="story-lab-header">
        <span className="story-lab-kicker">
          {isEn ? "Try it yourself · 02" : "Încearcă singur · 02"}
        </span>
        <strong>
          {isEn
            ? "What four pixels over a quarter of a second actually look like during Sit → Lie down"
            : "Cum arată în realitate cei patru pixeli pe un sfert de secundă între „Șezi” și „Culcat”"}
        </strong>
      </div>

      <div ref={boxRef} className="story-embed-stage review-paw-stage">
        {!bundle ? (
          <div className="loading-box">
            {isEn ? "Loading Alf's vector character…" : "Se încarcă desenul lui Alf…"}
          </div>
        ) : (
          <>
            <canvas ref={canvasRef} className="alf-canvas" />
            {zoomMode === "magnify" && (
              <span className="review-zoom-badge">
                {isEn
                  ? "4.4× zoom · ~4 px on sole for 0.25 s"
                  : "Lupă 4,4× · ~4 px pe talpă timp de 0,25 s"}
              </span>
            )}
          </>
        )}
      </div>

      <div className="story-lab-controls">
        <div
          className="seg-group seg-group-2"
          role="group"
          aria-label={isEn ? "Paw inspection scale" : "Scară vizualizare labă"}
        >
          <button
            type="button"
            className={`seg-btn${zoomMode === "real" ? " is-selected" : ""}`}
            onClick={() => setZoomMode("real")}
          >
            {isEn ? "Normal phone scale (1×)" : "Mărime normală pe ecran (1×)"}
          </button>
          <button
            type="button"
            className={`seg-btn${zoomMode === "magnify" ? " is-selected" : ""}`}
            onClick={() => setZoomMode("magnify")}
          >
            {isEn ? "Magnifier on front paws (4.4×)" : "Lupă pe labele din față (4,4×)"}
          </button>
        </div>
      </div>
    </figure>
  );
}

/**
 * Editorial Ledger #3 (Chapter 4): Clean architectural index of the 6 specialized
 * disciplines packed inside the 34 files (14,969 non-empty lines).
 */
export function SixDomainsLedger({ lang = "ro" }: { lang?: StoryLang }) {
  const isEn = lang === "en";

  const rows = isEn
    ? [
        {
          no: "01",
          title: "Video body tracking & asphalt flow",
          desc: "Following 17 joints on a moving dog alongside pebbles in the street to cancel out my hand shake.",
          meta: "3 files",
        },
        {
          no: "02",
          title: "24-bone ink deformation & springs",
          desc: "Bending one continuous outline without collapsing leg width at tight folds, plus tail and ear springs.",
          meta: "5 files",
        },
        {
          no: "03",
          title: "Live microphone audio filtering",
          desc: "Resampling raw phone audio on the fly without blurring short Romanian consonants like \"ș\" or \"s\".",
          meta: "3 files",
        },
        {
          no: "04",
          title: "On-device neural keyword spotter",
          desc: "Training and running a tiny network that tells five Romanian commands apart in one millisecond.",
          meta: "8 files",
        },
        {
          no: "05",
          title: "iPhone Safari & in-app browser rules",
          desc: "Handling the physical Silent switch, iOS permission ordering, and blocked mics inside LinkedIn or WhatsApp.",
          meta: "3 files",
        },
        {
          no: "06",
          title: "Buttonless trail gesture zones",
          desc: "Shaping invisible finger-guiding regions so Walk and Sit never fight each other on a phone screen.",
          meta: "12 files · UI & tests",
        },
      ]
    : [
        {
          no: "01",
          title: "Urmărire video și mișcarea asfaltului",
          desc: "Cele 17 puncte de pe corpul câinelui și pietricelele din asfalt, ca să scot mișcarea mâinii mele din mers.",
          meta: "3 fișiere",
        },
        {
          no: "02",
          title: "Desen continuu pe 24 de oase și arcuri",
          desc: "Îndoirea conturului fără să se subțieze picioarele în „Șezi”, plus arcurile fizice pe coadă și urechi.",
          meta: "5 fișiere",
        },
        {
          no: "03",
          title: "Filtrarea sunetului în timp real",
          desc: "Curățarea sunetului direct din microfon, fără să se piardă consoanele scurte din română precum „ș” sau „s”.",
          meta: "3 fișiere",
        },
        {
          no: "04",
          title: "Rețea neuronală pentru cinci cuvinte",
          desc: "Antrenarea și rularea pe telefon a modelului care recunoaște comenzile în română într-o milisecundă.",
          meta: "8 fișiere",
        },
        {
          no: "05",
          title: "Regulile încăpățânate de pe iPhone",
          desc: "Comutatorul fizic Silent, ordinea permisiunilor audio pe iOS și microfonul blocat în LinkedIn și WhatsApp.",
          meta: "3 fișiere",
        },
        {
          no: "06",
          title: "Zone invizibile de ghidaj pe potecă",
          desc: "Trecerea lină cu degetul între „La pas” și „Șezi” fără un ecran plin de butoane, plus testele și povestea.",
          meta: "12 fișiere · UI & teste",
        },
      ];

  return (
    <figure className="story-lab-card">
      <div className="story-lab-header">
        <span className="story-lab-kicker">
          {isEn ? "Under one roof · 03" : "Sub același acoperiș · 03"}
        </span>
        <strong>
          {isEn
            ? "Six specialties inside 34 files (~15,000 lines of code)"
            : "Șase specializări adunate în 34 de fișiere (~15.000 de linii de cod)"}
        </strong>
      </div>

      <ol className="review-ledger-list">
        {rows.map((r) => (
          <li key={r.no} className="review-ledger-item">
            <span className="review-ledger-no" aria-hidden="true">
              {r.no}
            </span>
            <div className="review-ledger-body">
              <div className="review-ledger-title-row">
                <strong className="review-ledger-title">{r.title}</strong>
                <span className="review-ledger-meta">{r.meta}</span>
              </div>
              <p className="review-ledger-desc">{r.desc}</p>
            </div>
          </li>
        ))}
      </ol>
    </figure>
  );
}
