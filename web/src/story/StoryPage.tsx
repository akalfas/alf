import { useEffect } from "react";
import { RawRigBundle } from "../engine/alfEngine";
import { StoryEpisodeNav } from "./ReviewStoryPage";
import { AntiPinchWidget, LiveAlfEmbed, StoryLang, StoryVideo } from "./StoryWidgets";

export function StoryPage({
  bundle,
  lang,
  onSwitchLang,
  onOpenStage,
  onOpenPart2,
}: {
  bundle: RawRigBundle | null;
  lang: StoryLang;
  onSwitchLang: (next: StoryLang) => void;
  onOpenStage: () => void;
  onOpenPart2: () => void;
}) {
  const isEn = lang === "en";

  useEffect(() => {
    document.documentElement.lang = isEn ? "en" : "ro";
    return () => {
      document.documentElement.lang = "ro";
    };
  }, [isEn]);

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
          {isEn ? "← Open Alf's stage" : "← Deschide scena cu Alf"}
        </a>

        <div className="story-topbar-right">
          <span className="story-topbar-meta">Andrei · Cot la Cot</span>
          <div className="story-lang-switch" role="group" aria-label="Language">
            <a
              href="/povestea"
              className={`story-lang-btn${!isEn ? " is-active" : ""}`}
              onClick={(e) => {
                e.preventDefault();
                onSwitchLang("ro");
              }}
            >
              RO
            </a>
            <a
              href="/story"
              className={`story-lang-btn${isEn ? " is-active" : ""}`}
              onClick={(e) => {
                e.preventDefault();
                onSwitchLang("en");
              }}
            >
              EN
            </a>
          </div>
        </div>
      </header>

      {isEn ? (
        <EnglishArticle
          bundle={bundle}
          onOpenStage={onOpenStage}
          onOpenPart2={onOpenPart2}
        />
      ) : (
        <RomanianArticle
          bundle={bundle}
          onOpenStage={onOpenStage}
          onOpenPart2={onOpenPart2}
        />
      )}
    </div>
  );
}

function RomanianArticle({
  bundle,
  onOpenStage,
  onOpenPart2,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
  onOpenPart2: () => void;
}) {
  return (
    <article className="story-article">
      <header className="story-hero">
        <StoryEpisodeNav
          activePart={1}
          lang="ro"
          onOpenPart1={() => {}}
          onOpenPart2={onOpenPart2}
        />
        <p className="story-eyebrow">Povestea din spatele proiectului · Partea 1</p>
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
          Eu sunt Andrei, lucrez la Cot la Cot, iar Alf este câinele meu: un Norwegian Elkhound cu
          blană deasă și coada mereu încolăcită pe spate. Tot ce vezi aici a plecat de la o filmare
          scurtă din telefon, făcută în timp ce mergeam amândoi pe stradă. Am vrut să văd dacă pot
          păstra felul exact în care calcă Alf în realitate și să-l pun într-un desen în tuș, pe
          care îl poți ghida cu degetul pe ecran.
        </p>
        <p className="story-ai-note">
          <strong>Notă:</strong> nu fac zi de zi nici urmărire video, nici animație 2D, nici modele
          audio, și nu m-am trezit peste noapte expert în toate trei. În tot acest experiment am
          tras din plin de unelte și agenți AI ca să scrie codul, să genereze voci sintetice de
          antrenament și să ajute la documentație și la acest articol, în timp ce eu am testat pe
          telefon și am corectat ce ieșea până a semănat cu Alf.
        </p>
      </header>

      <section className="story-section">
        <h2>„Ce mare scofală? Azi îi scrii două rânduri unui AI și îți face totul singur”</h2>
        <p>
          E primul gând pe care îl ai azi când vezi ceva nou pe ecran, și tot de acolo am plecat și
          eu. Dar dacă îi dai unei unelte AI o poză cu Alf și îi ceri să se ocupe singură de restul,
          primești exact ce scoate AI-ul lăsat de capul lui în aproape orice meserie: o medie
          generică ce arată acceptabil de la distanță și fals de îndată ce se uită atent cineva din
          domeniu. La o rasă mai rară ca Norwegian Elkhound, trăsăturile încep repede să semene a
          Husky sau a lup în timpul mișcărilor ample, pasul este inventat dintr-o medie a altor
          câini, iar la final rămâi cu un videoclip fix la care doar te uiți, fără să-l poți opri
          sau chema cu degetul.
        </p>
        <p>
          Exact de asta ne lovim zi de zi la{" "}
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>
          : lăsat singur, AI-ul toarnă repede ceva plauzibil, dar lipsit de nuanță. Treaba devine
          bună abia când vine lângă el specialistul care își cunoaște meseria (sau, aici, propriul
          câine), vede unde rezultatul sună sau se mișcă fals și corectează bucată cu bucată până își
          pune amprenta, iar sistemul încetează treptat să mai scoată umplutură generică. Cu Alf am
          făcut același exercițiu cap-coadă: am lăsat programele să ducă greul calculelor din
          filmare, iar eu am intervenit peste tot unde nu mai semăna cu câinele meu.
        </p>
        <p>
          Așa am păstrat pasul real al lui Alf fără să fiu animator de meserie, cu două compromisuri
          asumate: doar bucla de mers vine direct din clipul de pe stradă (pozițiile de{" "}
          <em>Stând</em>, <em>Șezi</em> și <em>Culcat</em> sunt posturi curățate separat pe același
          schelet), iar toată analiza grea s-a făcut o singură dată pe laptopul meu și a strâns
          desenul, oasele și mersul într-un fișier mic cât o poză. Pagina se deschide repede pe
          orice telefon, cu prețul că pe site te poți juca doar cu Alf, fără un buton în care să
          încarci pe loc alt câine.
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
          coatele, genunchii și labele) și, în paralel, urmărește pietricelele din asfalt ca să vadă
          cu cât s-a deplasat telefonul. Din filmare am păstrat o buclă curată de patru pași legați,
          exact în ritmul în care pășește Alf pe stradă.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/01-vitpose-v1.mp4" width={1280} height={360} />
          <figcaption className="story-caption">
            Stânga: punctele urmărite automat pe filmarea originală cu Alf. Dreapta: prima mea
            încercare desenată, cu piese separate prinse la încheieturi ca o marionetă.
          </figcaption>
        </figure>

        <p>
          Prima variantă pusă pe ecran călca în ritmul corect, dar nu semăna deloc a câinele meu.
          Fiecare bucată de picior se învârtea separat, cu crăpături vizibile la umăr și la șold, ca
          o jucărie articulată din lemn.
        </p>
      </section>

      <section className="story-section">
        <h2>2. Un singur contur continuu, ca o haină pe schelet</h2>
        <p>
          Ca linia pieptului și a spatelui să curgă firesc fără tăieturi la încheieturi, am renunțat
          la piesele decupate. Am desenat un contur întreg în tuș și i-am construit pe dinăuntru un
          schelet invizibil din 24 de oase. Când un os se mișcă, trage după el linia desenului din
          jurul lui, cam cum se îndoaie mâneca unei haine odată cu brațul.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/02-cutout-vs-skinned.mp4" width={1280} height={360} />
          <figcaption className="story-caption">
            Aceiași pași ai lui Alf: varianta din bucăți rigide (stânga) lângă varianta cu un singur
            contur continuu îndoit pe schelet (dreapta).
          </figcaption>
        </figure>
      </section>

      <section className="story-section">
        <h2>3. Faza cu picioarele „intrate la apă” când se așeza</h2>
        <p>
          Mersul arăta bine, așa că am trecut la comenzile de <em>Șezi</em> și <em>Culcat</em>.
          Acolo a apărut imediat un defect caraghios: cum își îndoia Alf piciorul din spate sub el
          ca să se așeze, gamba și laba se subțiau la jumătate. Arătau de parcă intraseră la apă la
          spălat.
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
              Desenul refăcut pe curat, cu Alf stând relaxat în picioare, labe proporționale, botul
              simplificat și coada desenată într-o singură linie deschisă.
            </figcaption>
          </figure>
        </div>

        <p>
          Motivul e simplu dacă îți imaginezi un furtun de grădină: când îl îndoi prea brusc la
          mijloc, pereții lui se turtesc spre interior. Fix asta pățea și desenul nostru acolo unde
          două oase făceau un unghi ascuțit. Am adăugat o regulă care păstrează lățimea piciorului la
          îndoiri strânse și am refăcut desenul de bază în picioare. Poți trage de cursorul de mai
          jos ca să vezi diferența chiar pe încheietura piciorului.
        </p>

        <AntiPinchWidget lang="ro" />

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

        <LiveAlfEmbed bundle={bundle} defaultXRay={true} lang="ro" />
      </section>

      <section className="story-section">
        <h2>5. Când l-am deschis pe un telefon adevărat</h2>
        <p>
          Pe laptop făcusem în dreapta un panou cu butoane pentru fiecare comandă. Când am deschis
          pagina pe telefonul meu, butoanele ocupau jumătate de ecran și toată interacțiunea semăna
          cu o telecomandă. Am vrut să văd dacă pot scăpa de butoane pe mobil și să-l ghidez direct
          cu degetul pe potecă. Au ieșit la iveală pe rând patru surprize:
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
            impuls tactil din Safari și un sunet foarte jos pe canalul media, sincronizate cu clipa
            în care îl chemi cu degetul, îl mângâi sau i se așază greutatea pe pământ.
          </li>
          <li>
            La primele teste, ca să-l pui în <em>Șezi</em> trebuia să vii cu degetul aproape peste
            capul lui. Acolo comanda de <em>Șezi</em> se bătea cap în cap cu cea de <em>La pas</em>{" "}
            și Alf intra într-o bâzâială caraghioasă, ridicându-se și așezându-se într-una. Am
            lărgit zonele astfel încât acum poți ridica liniștit degetul oriunde în fața lui ca să
            se așeze.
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
        <h2>6. Poteca nordică</h2>
        <p>
          După ce mișcarea a fost gata, l-am scos pe Alf din fundalul gol într-un decor de potecă
          nordică, desenat cu linii mai subțiri ca el să rămână mereu în prim-plan: munți și brazi
          care curg în ritmuri diferite în depărtare, codobaturi care își iau zborul când se apropie
          (făcându-i urechile să ciulească), iarbă care se îndoaie sub pași și fluturi care vin
          curioși în jurul degetului tău dacă ții mâna pe ecran.
        </p>
      </section>

      <section className="story-section">
        <h2>7. Al doilea experiment (Beta): comenzi vocale în română</h2>
        <p>
          În viața reală, Alf a învățat comenzile la{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          , așa că după ghidajul cu degetul am vrut să văd dacă poți lăsa telefonul pe masă și să îi
          vorbești tot pe românește: <em>„Pas”</em>, <em>„Stop”</em>, <em>„Șezi”</em>,{" "}
          <em>„Culcat”</em> și <em>„Bravo”</em>. Sună exagerat să antrenezi un model propriu doar
          pentru cinci cuvinte, dar am încercat pe rând variantele existente și niciuna nu se
          potrivea pe telefon.
        </p>
        <p>
          Dictarea obișnuită din browser e gândită pentru propoziții întregi: așteaptă aproape o
          secundă de liniște ca să fie sigură că ai terminat de vorbit și încurcă des cuvinte scurte
          în română precum <em>„Șezi”</em> cu <em>„șase”</em> sau <em>„Pas”</em> cu <em>„azi”</em>.
          Nu am vrut nici să trimit microfonul deschis al oamenilor către un server extern pentru un
          simplu joc, iar modelele mari de transcriere rulate direct în pagină cer zeci de megabytes
          descărcați pe telefon doar ca să deosebească cinci comenzi.
        </p>
        <p>
          Așa că am antrenat un model mic care rulează direct în telefon, fără să trimită sunetul
          nicăieri în afară. M-am înregistrat pe telefon rostind comenzile prin casă și am completat
          setul cu voci sintetice generate cu AI în română (ca să acopăr mai multe timbre, ultima
          comandă adăugată, <em>„Stop”</em>, și cuvinte apropiate ca sunet pe care să le ignore:{" "}
          <em>călcat</em>, <em>mâncat</em>, <em>șase</em>, <em>lasă</em>, <em>tot</em>,{" "}
          <em>opt</em>). Ca Alf să pară atent din prima clipă în care deschizi gura, ascultarea se
          face în doi pași: cum îți simte vocea ciulește urechile, iar imediat ce termini cuvântul
          face mișcarea.
        </p>
        <p>
          Lăsate de capul lor, și vocile generate de AI au scos la început destul balast: cuvântul{" "}
          <em>„Stop”</em> fusese citit cu accent american și rata complet pronunția noastră scurtă
          din română până am refăcut eșantioanele. Cea mai haioasă pățanie a apărut însă în liniște
          deplină: îi spuneam <em>„Pas, pas”</em>, Alf pornea ascultător la trap, iar după nici o
          secundă își arunca singur o recompensă de parcă îi strigase cineva <em>„Bravo!”</em>.
          Uitasem să șterg ultima secundă ascultată după o comandă recunoscută, așa că silaba{" "}
          <em>„Pas”</em> mai rămânea o clipă în urmă, tăiată pe jumătate, și din bucata rămasă i se
          părea că aude <em>„Bravo”</em>.
        </p>
        <p>
          De aceea butonul de microfon poartă încă eticheta <strong>Beta</strong>: am curățat rând
          pe rând bâlbele astea (inclusiv fereastra internă din LinkedIn și WhatsApp pe iPhone, unde
          încercarea de a sări automat în Safari îngheța sunetul până la Refresh, așa că pagina îți
          copiază cinstit linkul), dar următorul pas firesc este să strâng înregistrări de la mai
          mulți oameni reali și din zgomot de stradă, inclusiv pentru <em>„Stop”</em>, rămas încă
          doar pe voci sintetice.
        </p>
      </section>

      <section className="story-section">
        <h2>8. De la bordul de avion înapoi la o plimbare liniștită</h2>
        <p>
          Pe măsură ce am tot adăugat piese în timpul lucrului, ecranul de pe laptop ajunsese să
          arate ca un bord de avion: rânduri dublate de butoane, cifre prin colțuri și cursoare
          peste tot. M-au ajutat cât timp reglam mișcarea și microfonul, dar la final furau ochii
          fix de la câine.
        </p>
        <p>
          Înainte să-l public am strâns toate uneltele de atelier la o parte (codul rămâne deschis
          pe{" "}
          <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
            GitHub
          </a>{" "}
          pentru cine vrea să vadă bucătăria internă) și am lăsat poteca liberă și pe calculator, cu
          câteva comenzi simple jos pentru mouse. Singurul semn rămas în colțul din dreapta-jos este
          o dungă subțire verde care arată cât de tare muncește telefonul tău; mai tot timpul stă
          jos, semn că telefonul abia simte efortul în timp ce Alf respiră liniștit pe cărare. Cam
          asta mi-a rămas în cap după tot experimentul: uneltele de azi pot schița repede aproape
          orice, dar până iese ceva viu tot e nevoie de cineva lângă ele care să știe cum calcă, de
          fapt, câinele pe stradă.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/04-real-vs-final.mp4" width={1280} height={720} />
          <figcaption className="story-caption">
            De unde am plecat și unde am ajuns: filmarea din telefon de pe stradă (stânga) lângă
            varianta finală de pe web, pornind la comanda „Pas” exact în ritmul lui real (dreapta).
          </figcaption>
        </figure>

        <div className="story-next-part-card">
          <div>
            <span className="story-lab-kicker">Continuarea poveștii · Partea a doua</span>
            <strong>
              Șase manuale de specialitate, un câine adevărat și întrebarea „contribuția mea unde
              e?”
            </strong>
            <p>
              Ce a scos la iveală review-ul făcut la rece după lansare și unde se termină ce știe
              AI-ul din cărți.
            </p>
          </div>
          <a
            href="/sub-capota"
            className="story-next-part-link"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart2();
            }}
          >
            Citește Partea 2 →
          </a>
        </div>

        <div className="story-cta-box">
          <div>
            <strong>Ieși cu Alf pe potecă pe tot ecranul</strong>
            <p>
              Pe telefon, deschide scena principală în Safari sau Chrome: îl poți ghida cu degetul
              pe orizontală sau poți apăsa pe microfonul Beta din colț ca să-i spui direct „Pas”,
              „Stop”, „Șezi”, „Culcat” și „Bravo”.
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
  );
}

function EnglishArticle({
  bundle,
  onOpenStage,
  onOpenPart2,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
  onOpenPart2: () => void;
}) {
  return (
    <article className="story-article">
      <header className="story-hero">
        <StoryEpisodeNav
          activePart={1}
          lang="en"
          onOpenPart1={() => {}}
          onOpenPart2={onOpenPart2}
        />
        <p className="story-eyebrow">Behind the project · Part One</p>
        <h1 className="story-title">
          How I brought my dog Alf from a phone clip on the street into a living ink drawing on the web
        </h1>
        <p className="story-byline">
          By <strong>Andrei</strong> (
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>
          ) · starring Alf ·{" "}
          <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
            Code on GitHub
          </a>
        </p>
        <p className="story-lede">
          I'm Andrei, I work at Cot la Cot, and Alf is my dog: a thick-coated Norwegian Elkhound
          with his tail always curled tightly over his back. Everything on this page started from a
          short phone clip I recorded while we were walking down the street together. I wanted to
          see if I could keep the exact way Alf steps in real life and put him inside a simple ink
          drawing you can guide with your finger on screen.
        </p>
        <p className="story-ai-note">
          <strong>Note:</strong> I don't work in video tracking, 2D animation, or audio models day
          to day, and I didn't become an expert in all three overnight. I leaned heavily on AI tools
          and coding agents across this whole experiment to write the code, generate synthetic
          training voices, and help draft the docs and this article, while testing on my phone and
          nudging things back in line until he looked and acted like Alf.
        </p>
      </header>

      <section className="story-section">
        <h2>"What's the big deal? Doesn't AI build things like this on its own now?"</h2>
        <p>
          It's a fair reaction today, and it's the first thing I tried too. Give an AI video tool a
          photo of Alf and ask it to handle the rest, and you get what AI produces on its own in
          almost any profession: a generic average that looks passable from across the room and
          falls apart as soon as someone who knows the subject looks closely. On a less common breed
          like a Norwegian Elkhound, his features quickly drift toward a Husky or a wolf once he
          moves, his stride is invented from thousands of other dogs, and what comes back is a fixed
          video clip you can only watch, unable to stop him mid-step or guide him with your finger.
        </p>
        <p>
          We run into this exact pattern every day at{" "}
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>{" "}
          (Romanian for <em>"side by side"</em>): left to itself, AI pours out fast, generic filler.
          Work gets good when a specialist steps in side by side, spots every place where the output
          sounds or moves wrong, and corrects it piece by piece until their own judgment sticks and
          the system stops churning out generic slop. Building Alf followed that same loop on
          something personal: letting software handle the heavy math from the street clip while
          stepping in by hand wherever he stopped looking or acting like my dog.
        </p>
        <p>
          That let me keep Alf's actual stride without being an animator by trade, with two honest
          trade-offs: only the walking loop comes straight from that street video (while{" "}
          <em>Stand</em>, <em>Sit</em>, and <em>Lie down</em> were cleaned up separately on the same
          skeleton), and all the heavy video processing ran once on my laptop to pack the drawing,
          bones, and walk into a single file the size of one photo. The page opens right away on any
          phone, though it means you can only play with Alf here, with no button to upload another
          dog.
        </p>
      </section>

      <section className="story-section">
        <h2>1. A handheld street clip and a wooden puppet</h2>
        <p>
          When you film your dog by hand while walking next to him, two things move in the frame at
          once: the dog and your own hand. If you read the leg positions straight off the video
          without correcting for that, the dog looks like he is slipping in place every time you
          speed up your own step.
        </p>
        <p>
          To take my hand movement out of the picture, I ran a tracker that spots 17 body points on
          Alf in every frame (nose tip, neck, base of the tail, shoulders, elbows, knees, and paws)
          while separately watching the pebbles in the asphalt to measure how far the phone moved.
          From that clip I cut out a clean loop of four full steps that keeps Alf's real pace on the
          street.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/01-vitpose-v1.mp4" width={1280} height={360} />
          <figcaption className="story-caption">
            Left: the body points tracked automatically on the original street clip of Alf. Right:
            my first drawn attempt, made of separate cutouts pinned at the joints like a puppet.
          </figcaption>
        </figure>

        <p>
          That first version stepped in the right rhythm, but he looked nothing like my dog. Every
          leg segment rotated on its own, leaving gaps at the shoulder and hip like a jointed wooden
          toy.
        </p>
      </section>

      <section className="story-section">
        <h2>2. One continuous outline, like a sleeve over an arm</h2>
        <p>
          To keep the line of his chest and back unbroken across the joints, I replaced the separate
          cutout pieces with a single continuous ink outline over a hidden 24-bone skeleton. As each
          bone moves, it pulls the nearby ink line along with it, much like a coat sleeve bends
          naturally with your arm.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/02-cutout-vs-skinned.mp4" width={1280} height={360} />
          <figcaption className="story-caption">
            The exact same steps from Alf's walk: separate rigid pieces on the left next to a single
            continuous outline bending over the skeleton on the right.
          </figcaption>
        </figure>
      </section>

      <section className="story-section">
        <h2>3. The "shrunk in the wash" back legs when sitting</h2>
        <p>
          Walking looked natural, so I moved on to <em>Sit</em> and <em>Lie down</em>. Right away a
          funny bug popped up: the moment Alf folded his back legs tightly underneath him to sit,
          his lower leg and paw thinned out to half their width, as if they had shrunk in the
          laundry.
        </p>

        <div className="story-split-grid">
          <figure className="story-media-card">
            <img
              className="story-img"
              src="/story/03-skinny-legs-bug.jpg"
              alt="Screenshot showing the shrunken back legs in the Sit pose before fixing joint volume"
              loading="lazy"
            />
            <figcaption className="story-caption">
              An actual test screenshot: folding the back ankle tightly in Sit collapsed half the
              leg's width.
            </figcaption>
          </figure>

          <figure className="story-media-card">
            <img
              className="story-img story-svg-preview"
              src="/story/alf-clean-contur.svg"
              alt="Clean standing ink illustration of Alf"
              loading="lazy"
            />
            <figcaption className="story-caption">
              The redrawn base illustration with Alf standing relaxed, sturdy Elkhound paws, a
              cleaner muzzle, and an open spiral tail.
            </figcaption>
          </figure>
        </div>

        <p>
          Picture bending a garden hose sharply in the middle: its walls pinch inward at the crease.
          Our drawing was doing the exact same thing wherever two bones met at a steep angle. Adding
          a rule that pushes the outline back to its normal width at tight bends, alongside a
          cleaner standing base drawing, solved it. Drag the slider below to watch what happens at
          the ankle joint.
        </p>

        <AntiPinchWidget lang="en" />

        <p>
          At the same stage I also simplified the palette. Early on I had tinted the far-side legs a
          darker beige, worried all four legs would tangle together otherwise. In a still screenshot
          that extra tint helps a bit, though in motion a plain black-and-white drawing looked much
          cleaner because your eye tells the legs apart from the alternating rhythm of his stride.
        </p>
      </section>

      <section className="story-section">
        <h2>4. His curled tail, his ears, and the small things that make him feel alive</h2>
        <p>
          A video tracker only follows main leg and spine joints; it knows nothing about Alf's
          curled tail bouncing on his back or how his ears perk up when he stops short and looks up
          at me. Without those small reactions, he still felt a little stuffed.
        </p>
        <p>
          So I hooked his tail, his ears, and his chest fur up to three invisible springs: whenever
          Alf starts trotting, stops, or catches a treat, they sway on their own from momentum. When
          he stays still, his chest rises and falls with a gentle breath, and his head tilts to
          follow wherever you hold your finger on screen.
        </p>

        <LiveAlfEmbed bundle={bundle} defaultXRay={true} lang="en" />
      </section>

      <section className="story-section">
        <h2>5. Opening it on a real phone</h2>
        <p>
          On my laptop I had built a sidebar of buttons for each command. The first time I opened
          the page on my phone, those buttons ate half the screen and made the whole thing feel like
          a TV remote. Wanting to clear the buttons away on mobile and guide Alf directly with a
          finger on the path uncovered four surprises in a row:
        </p>
        <ul className="story-list">
          <li>
            Holding the phone vertically left no room ahead of his nose, so Alf hit the edge of the
            screen in two steps. On mobile the page now nudges you to rotate into Landscape, opening
            up the whole trail ahead of him.
          </li>
          <li>
            On an iPhone you could feel nothing at all under your thumb: iOS blocks standard browser
            vibration, and the physical <em>Silent</em> switch on the side of the phone mutes normal
            web audio. Pairing Safari's subtle switch tap with a very low sound pulse on the media
            channel let you feel your hand cues, petting, and his weight settling into a sit.
          </li>
          <li>
            In early tests, luring him into a <em>Sit</em> required dragging your finger right over
            the top of his head. Right there, the <em>Sit</em> zone collided with the <em>Walk</em>{" "}
            zone, sending Alf into an awkward jitter between sitting and stepping forward. Widening
            the zones let you raise your finger comfortably anywhere in front of him so he sits down
            and stays put.
          </li>
          <li>
            Once I wiped every button off the fullscreen view, the first friends I sent the link to
            watched Alf breathe on the trail and never realized they could guide him with their
            finger. That led to the short 3-move animated hint at the start, which shows what your
            hand can do and then disappears for good.
          </li>
        </ul>
      </section>

      <section className="story-section">
        <h2>6. The Nordic trail</h2>
        <p>
          Once his movement felt right, I took Alf out of the blank test room and placed him on a
          Nordic park path drawn with finer ink lines so his black-and-white silhouette stays front
          and center: distant hills and pines scrolling at different speeds, wagtails that take
          flight as he trots past (making his ears perk up), grass bending under his paws, and
          butterflies that drift over to circle your finger if you hold your hand on screen.
        </p>
      </section>

      <section className="story-section">
        <h2>7. Second experiment (Beta): voice commands in Romanian</h2>
        <p>
          In real life, Alf learned his manners in Romanian at{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          , so after finger luring I wanted to see if you could set your phone down and speak those
          same words to him on the web: <em>"Pas"</em> (walk), <em>"Stop"</em>, <em>"Șezi"</em>{" "}
          (sit, pronounced <em>"shezi"</em>), <em>"Culcat"</em> (lie down), and <em>"Bravo"</em>.
          Training a custom voice model for five words sounds excessive, so I tried the existing
          browser options first and ran into a problem with each one on a phone.
        </p>
        <p>
          Built-in browser dictation is made for full sentences: it waits nearly a second of silence
          to be sure you finished talking and regularly turns short Romanian words like{" "}
          <em>"Șezi"</em> or <em>"Pas"</em> into <em>"șase"</em> (six) or <em>"azi"</em> (today).
          Streaming an open microphone to a remote server felt wrong for a small public toy, and
          running a general-purpose speech model in the page asks mobile visitors for a hefty
          download just to tell five words apart.
        </p>
        <p>
          So I trained a tiny model that runs on the phone itself, without sending microphone audio
          anywhere. I recorded myself on my phone speaking the commands around the house, then
          padded that set out with AI-generated Romanian voices (to cover different voice timbres,{" "}
          <em>"Stop"</em>, which I added last, and close-sounding words to ignore like{" "}
          <em>călcat</em>, <em>șase</em>, or <em>lasă</em>). To make Alf react the moment you open
          your mouth, listening happens in two steps: the instant he hears your voice he perks his
          ears, and right after you finish the word he carries out the command.
        </p>
        <p>
          Left on their own, those AI-generated voices produced plenty of junk at first too: early
          clips read <em>"Stop"</em> with a broad American vowel that missed our short Romanian
          pronunciation until I regenerated them. My favorite moment happened in a quiet room: I
          would say <em>"Pas, pas"</em>, Alf would trot forward on cue, and less than a second later
          he would toss himself a treat in dead silence as if someone had cheered <em>"Bravo!"</em>.
          I had forgotten to clear the last second of audio after he recognized a command, so the
          word <em>"Pas"</em> lingered for a split second, chopped in half, and that leftover
          fragment sounded just like <em>"Bravo"</em> to him.
        </p>
        <p>
          That's why the microphone button still carries a <strong>Beta</strong> tag. I ironed out
          those rough edges one by one, including LinkedIn and WhatsApp's built-in browsers on
          iPhones, where trying to bounce straight into Safari froze the sound until you hit Refresh
          (so the page now simply copies the link for you). The natural next step is gathering
          recordings from more real voices and outdoor street noise, including real samples for{" "}
          <em>"Stop"</em>, which still runs on synthetic voices alone.
        </p>
      </section>

      <section className="story-section">
        <h2>8. From an airplane cockpit back to a quiet walk</h2>
        <p>
          While building all of these pieces, the laptop screen slowly turned into an airplane
          cockpit: duplicate rows of buttons, numbers tucked into every corner, and sliders all over
          the place. They helped while I was tuning his movement and testing the microphone, but by
          the end they pulled your eyes away from the dog.
        </p>
        <p>
          Before sharing the page I packed all those workshop tools out of sight (all the code stays
          open on{" "}
          <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
            GitHub
          </a>{" "}
          for anyone curious) and opened up the full trail on computers too, with just a small row
          of commands at the bottom if you're using a mouse. The only indicator left in the bottom
          corner is a thin green line showing how hard your phone is working. Most of the time it
          stays flat near the bottom, since the drawing and voice listening barely wake the phone up
          while Alf breathes on the path.
        </p>
        <p>
          That was my main takeaway from the whole experiment: modern tools can rough out almost
          anything in minutes, but turning that first draft into something alive still takes someone
          standing beside them who knows how the dog actually walks down the street.
        </p>

        <figure className="story-media-card">
          <StoryVideo src="/story/04-real-vs-final.mp4" width={1280} height={720} />
          <figcaption className="story-caption">
            Where it started and where it landed: the handheld street clip from my phone on the
            left, next to the finished web character stepping off on "Pas" in his exact real-world
            stride on the right.
          </figcaption>
        </figure>

        <div className="story-next-part-card">
          <div>
            <span className="story-lab-kicker">Follow-up · Part Two</span>
            <strong>
              Six textbooks, a real dog, and the question &ldquo;where was my contribution?&rdquo;
            </strong>
            <p>
              What came out of a cold review after launch, and where textbook intelligence stops
              short of human empathy.
            </p>
          </div>
          <a
            href="/under-the-hood"
            className="story-next-part-link"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart2();
            }}
          >
            Read Part 2 →
          </a>
        </div>

        <div className="story-cta-box">
          <div>
            <strong>Take Alf out on the fullscreen trail</strong>
            <p>
              On a phone, open the main stage in Safari or Chrome: guide Alf side by side with your
              finger in Landscape, or tap the Beta mic button in the corner and try saying "Pas",
              "Stop", "Șezi", "Culcat", and "Bravo".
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
            Open fullscreen stage
          </a>
        </div>
      </section>
    </article>
  );
}
