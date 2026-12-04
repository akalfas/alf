import { RawRigBundle } from "../engine/alfEngine";
import { AntiPinchWidget, LiveAlfEmbed } from "./StoryWidgets";

export function StoryPage({
  bundle,
  onOpenStage,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
}) {
  return (
    <div className="story-shell">
      <header className="story-topbar">
        <a
          href="/"
          className="story-back-link"
          onClick={(e) => {
            e.preventDefault();
            onOpenStage();
          }}
        >
          ← Deschide scena cu Alf
        </a>
        <span className="story-topbar-meta">Andrei · Cot la Cot</span>
      </header>

      <article className="story-article">
        <header className="story-hero">
          <p className="story-eyebrow">Povestea din spatele proiectului</p>
          <h1 className="story-title">
            Cum l-am adus pe Alf, câinele meu, dintr-un clip de pe stradă într-o ilustrație vie pe web
          </h1>
          <p className="story-byline">
            De <strong>Andrei</strong> (
            <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
              Cot la Cot
            </a>
            ) · cu Alf în rolul principal ·{" "}
            <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
              Codul pe GitHub
            </a>
          </p>
          <p className="story-lede">
            Eu sunt Andrei, lucrez la Cot la Cot, iar Alf este câinele meu: un Norwegian Elkhound
            cu blană deasă și coada mereu încolăcită pe spate. Tot ce vezi aici a plecat de la o
            filmare scurtă din telefon, făcută în timp ce mergeam amândoi pe stradă. Am vrut să văd
            dacă pot păstra felul exact în care calcă Alf în realitate și să-l pun într-un desen în
            tuș, pe care îl poți ghida cu degetul pe ecran.
          </p>
        </header>

        <section className="story-section">
          <h2>De ce nu am folosit pur și simplu un generator AI de video?</h2>
          <p>
            Generatoarele AI de azi pot anima o poză cu câinele tău, dar au două limite de care te
            lovești imediat: mișcarea picioarelor este inventată dintr-o medie a altor câini (iar la
            o rasă mai rară ca Norwegian Elkhound trăsăturile încep repede să semene a Husky sau lup
            în timpul mișcărilor ample), și la final primești un videoclip fix la care doar te uiți,
            fără să-l poți opri sau chema la jumătatea pasului cu degetul.
          </p>
          <p>
            La polul celălalt, programele clasice de animație 2D folosite în jocuri îți dau control
            în timp real, cu condiția să știi să desenezi și să animezi de mână mersul unui câine în
            patru labe, lucru greu de nimerit fără să pară că plutește. Extrăgând mișcarea din
            filmare am păstrat pasul real al lui Alf fără să fiu animator de meserie, cu un compromis
            cinstit: doar bucla de mers vine direct din clipul de pe stradă, în timp ce pozițiile de{" "}
            <em>Stând</em>, <em>Șezi</em> și <em>Culcat</em> sunt posturi curățate separat și legate
            de același schelet.
          </p>
          <p>
            Tot de aceea am împărțit munca în două: toată analiza grea a filmării s-a făcut o
            singură dată pe laptopul meu și a strâns desenul, oasele și mersul într-un singur fișier
            mic cât o poză (244 KB). Așa pagina se deschide aproape instantaneu pe orice telefon,
            fără să-ți consume bateria sau traficul de date, cu prețul că pe site te poți juca doar
            cu Alf, fără să poți încărca pe loc un filmuleț cu alt câine.
          </p>
        </section>

        <section className="story-section">
          <h2>1. O filmare din mers și prima păpușă din bucăți</h2>
          <p>
            Când îți filmezi câinele din mână în timp ce mergi pe lângă el, în imagine se mișcă două
            lucruri deodată: câinele și mâna ta. Dacă iei poziția picioarelor direct din video fără
            nicio corecție, câinele pare că alunecă pe gheață ori de câte ori iuțești tu pasul.
          </p>
          <p>
            Ca să scot mișcarea mâinii mele din ecuație, am folosit un program care recunoaște 17
            puncte pe corpul câinelui în fiecare cadru (vârful botului, gâtul, baza cozii, umerii,
            coatele, genunchii și labele) și, în paralel, urmărește pietricelele din asfalt ca să
            vadă cu cât s-a deplasat telefonul. Din filmare am păstrat o buclă curată de patru pași
            legați, exact în ritmul în care pășește Alf pe stradă.
          </p>

          <figure className="story-media-card">
            <video
              className="story-video"
              src="/story/01-vitpose-v1.mp4"
              autoPlay
              loop
              muted
              playsInline
            />
            <figcaption className="story-caption">
              Stânga: punctele urmărite automat pe filmarea originală cu Alf. Dreapta: prima mea
              încercare desenată, cu piese separate prinse la încheieturi ca o marionetă.
            </figcaption>
          </figure>

          <p>
            Prima variantă pusă pe ecran călca în ritmul corect, dar nu semăna deloc a câinele meu.
            Fiecare bucată de picior se învârtea separat, cu crăpături vizibile la umăr și la șold,
            ca o jucărie articulată din lemn.
          </p>
        </section>

        <section className="story-section">
          <h2>2. Un singur contur continuu, ca o haină pe schelet</h2>
          <p>
            Ca linia pieptului și a spatelui să curgă firesc fără tăieturi la încheieturi, am
            renunțat la piesele decupate. Am desenat un contur întreg în tuș și i-am construit pe
            dinăuntru un schelet invizibil din 24 de oase. Când un os se mișcă, trage după el
            linia desenului din jurul lui, cam cum se îndoaie mâneca unei haine odată cu brațul.
          </p>

          <figure className="story-media-card">
            <video
              className="story-video"
              src="/story/02-cutout-vs-skinned.mp4"
              autoPlay
              loop
              muted
              playsInline
            />
            <figcaption className="story-caption">
              Aceiași pași ai lui Alf: varianta din bucăți rigide (stânga) lângă varianta cu un
              singur contur continuu îndoit pe schelet (dreapta).
            </figcaption>
          </figure>
        </section>

        <section className="story-section">
          <h2>3. Faza cu picioarele „intrate la apă” când se așeza</h2>
          <p>
            Mersul arăta bine, așa că am trecut la comenzile de <em>Șezi</em> și <em>Culcat</em>.
            Acolo a apărut imediat un defect caraghios: cum își îndoia Alf piciorul din spate sub el
            ca să se așeze, gamba și laba se subțiau la jumătate. Arătau de parcă intraseră la apă
            la spălat.
          </p>

          <div className="story-split-grid">
            <figure className="story-media-card">
              <img
                className="story-img"
                src="/story/03-skinny-legs-bug.jpg"
                alt="Captura cu picioarele subțiate în poziția Șezi înainte de corecție"
                loading="lazy"
              />
              <figcaption className="story-caption">
                Captura reală din timpul testelor: când încheietura din spate se îndoia strâns în
                „Șezi”, piciorul își pierdea jumătate din grosime.
              </figcaption>
            </figure>

            <figure className="story-media-card">
              <img
                className="story-img story-svg-preview"
                src="/story/alf-clean-contur.svg"
                alt="Ilustrația curată a lui Alf stând relaxat în picioare"
                loading="lazy"
              />
              <figcaption className="story-caption">
                Desenul refăcut pe curat, cu Alf stând relaxat în picioare, labe proporționale,
                botul simplificat și coada desenată într-o singură linie deschisă.
              </figcaption>
            </figure>
          </div>

          <p>
            Motivul e simplu dacă îți imaginezi un furtun de grădină: când îl îndoi prea brusc la
            mijloc, pereții lui se turtesc spre interior. Fix asta pățea și desenul nostru acolo
            unde două oase făceau un unghi ascuțit. Am adăugat o regulă care păstrează lățimea
            piciorului la îndoiri strânse și am refăcut desenul de bază în picioare. Poți trage de
            cursorul de mai jos ca să vezi diferența chiar pe încheietura piciorului.
          </p>

          <AntiPinchWidget />

          <p>
            Tot atunci am simplificat și culorile. La început vopsisem picioarele de pe partea
            cealaltă a corpului într-un bej mai închis, de teamă că altfel se vor încurca între ele.
            Într-o poză statică nuanța diferită ajută puțin, dar în mișcare desenul simplu în alb și
            negru s-a dovedit mult mai curat, fiindcă ochiul distinge picioarele din ritmul în care
            pășesc pe rând.
          </p>
        </section>

        <section className="story-section">
          <h2>4. Coada încolăcită, urechile și detaliile care îl fac viu</h2>
          <p>
            Programul care citește filmarea vede doar articulațiile mari; nu știe nimic despre coada
            încolăcită pe spate a lui Alf sau despre cum îi tresar urechile când se oprește brusc și
            se uită la mine. Fără micile reacții de felul ăsta, câinele părea în continuare puțin
            împăiat.
          </p>
          <p>
            Așa că am legat coada, urechile și blana de pe piept de trei arcuri invizibile: când Alf
            pornește, se oprește sau prinde o recompensă, ele se leagănă din inerție în ritmul lor.
            Când stă liniștit pe loc, i-am adăugat și o respirație ușoară a pieptului, iar capul
            urmărește mereu locul în care pui degetul pe ecran.
          </p>

          <LiveAlfEmbed bundle={bundle} defaultXRay={true} fullPlayground={false} />
        </section>

        <section className="story-section">
          <h2>5. Când l-am deschis pe un telefon adevărat</h2>
          <p>
            Pe laptop făcusem în dreapta un panou cu butoane pentru fiecare comandă. Când am deschis
            pagina pe telefonul meu, butoanele ocupau jumătate de ecran și toată interacțiunea
            semăna cu o telecomandă. Am vrut să văd dacă pot scăpa de butoane pe mobil și să-l
            ghidez direct cu degetul pe potecă. Au ieșit la iveală pe rând patru surprize:
          </p>
          <ul className="story-list">
            <li>
              Cu telefonul ținut vertical, Alf ajungea în doi pași la marginea ecranului și nu mai
              aveai loc în fața botului lui. De aceea pe mobil pagina îți sugerează să întorci
              telefonul pe orizontală, unde ai toată aleea deschisă.
            </li>
            <li>
              Pe iPhone nu se simțea absolut nimic sub deget: browserul de pe iOS nu lasă site-urile
              să folosească vibrația clasică, iar comutatorul fizic <em>Silent</em> de pe marginea
              telefonului taie sunetele obișnuite. Până la urmă am găsit o combinație între micul
              impuls tactil din Safari și un sunet foarte jos pe canalul media, sincronizate exact
              cu clipa în care laba din față atinge pământul sau câinele se așază.
            </li>
            <li>
              La primele teste, ca să-l pui în <em>Șezi</em> trebuia să vii cu degetul aproape peste
              capul lui. Acolo comanda de <em>Șezi</em> se bătea cap în cap cu cea de{" "}
              <em>La pas</em> și Alf intra într-o bâzâială caraghioasă, ridicându-se și așezându-se
              într-una. Am lărgit zonele astfel încât acum poți ridica liniștit degetul oriunde în
              fața lui ca să se așeze.
            </li>
            <li>
              După ce am ras toate butoanele de pe ecran, primii prieteni cărora le-am trimis linkul
              s-au uitat la Alf cum respiră pe potecă și nici măcar nu și-au dat seama că îl pot
              comanda cu degetul. Așa a apărut ghidul animat în trei mișcări scurte de la intrare,
              care îți arată ce poți face și dispare apoi de tot.
            </li>
          </ul>
        </section>

        <section className="story-section">
          <h2>6. Poteca nordică și ce urmează</h2>
          <p>
            La final l-am scos pe Alf din fundalul gol într-un decor de potecă nordică, desenat cu
            linii mai subțiri ca el să rămână mereu în prim-plan: munți și brazi care curg în ritmuri
            diferite în depărtare, codobaturi care își iau zborul când se apropie (făcându-i urechile
            să ciulească), iarbă care se îndoaie sub pași și fluturi care vin curioși în jurul
            degetului tău dacă ții mâna pe ecran.
          </p>
          <p>
            Ghidajul cu degetul a fost primul nostru experiment de interacțiune fără butoane pe
            mobil; următorul pe listă este să îl lăsăm pe Alf să răspundă direct la voce. Dacă vrei
            să arunci un ochi și peste codul și calculele din spate, tot proiectul este public pe{" "}
            <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
              GitHub (akalfas/alf)
            </a>
            .
          </p>

          <LiveAlfEmbed bundle={bundle} defaultXRay={false} fullPlayground={true} />

          <div className="story-cta-box">
            <div>
              <strong>Ieși cu Alf pe potecă pe tot ecranul</strong>
              <p>
                Pe telefon, deschide scena principală și întoarce ecranul pe orizontală: ține
                degetul apăsat în fața lui Alf ca să meargă cot la cot cu tine, ridică mâna pentru
                Șezi, coboar-o spre pământ pentru Culcat sau atinge-l ca să-i arunci o recompensă.
              </p>
            </div>
            <a
              href="/"
              className="story-cta-btn"
              onClick={(e) => {
                e.preventDefault();
                onOpenStage();
              }}
            >
              Intră pe potecă
            </a>
          </div>
        </section>
      </article>
    </div>
  );
}
