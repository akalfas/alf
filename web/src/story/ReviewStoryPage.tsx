import { useEffect } from "react";
import { RawRigBundle } from "../engine/alfEngine";
import {
  FourPixelPawWidget,
  NetworkWeightWidget,
  SixDomainsLedger,
} from "./ReviewWidgets";
import { StoryLang } from "./StoryWidgets";

export function StoryEpisodeNav({
  activePart,
  lang,
  onOpenPart1,
  onOpenPart2,
}: {
  activePart: 1 | 2;
  lang: StoryLang;
  onOpenPart1: () => void;
  onOpenPart2: () => void;
}) {
  const isEn = lang === "en";
  return (
    <nav
      className="story-episode-nav"
      aria-label={isEn ? "Article chapters" : "Părțile poveștii"}
    >
      <a
        href={isEn ? "/story" : "/povestea"}
        className={`story-episode-pill${activePart === 1 ? " is-current" : ""}`}
        aria-current={activePart === 1 ? "page" : undefined}
        onClick={(e) => {
          e.preventDefault();
          if (activePart !== 1) onOpenPart1();
        }}
      >
        {isEn ? "Part 1 · Building Alf" : "Partea 1 · Construcția"}
      </a>
      <a
        href={isEn ? "/under-the-hood" : "/sub-capota"}
        className={`story-episode-pill${activePart === 2 ? " is-current" : ""}`}
        aria-current={activePart === 2 ? "page" : undefined}
        onClick={(e) => {
          e.preventDefault();
          if (activePart !== 2) onOpenPart2();
        }}
      >
        {isEn ? "Part 2 · Under the hood" : "Partea 2 · Sub capotă"}
      </a>
    </nav>
  );
}

export function ReviewStoryPage({
  bundle,
  lang,
  onSwitchLang,
  onOpenStage,
  onOpenPart1,
}: {
  bundle: RawRigBundle | null;
  lang: StoryLang;
  onSwitchLang: (next: StoryLang) => void;
  onOpenStage: () => void;
  onOpenPart1: () => void;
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
              href="/sub-capota"
              className={`story-lang-btn${!isEn ? " is-active" : ""}`}
              onClick={(e) => {
                e.preventDefault();
                onSwitchLang("ro");
              }}
            >
              RO
            </a>
            <a
              href="/under-the-hood"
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
        <EnglishReviewArticle
          bundle={bundle}
          onOpenStage={onOpenStage}
          onOpenPart1={onOpenPart1}
        />
      ) : (
        <RomanianReviewArticle
          bundle={bundle}
          onOpenStage={onOpenStage}
          onOpenPart1={onOpenPart1}
        />
      )}
    </div>
  );
}

function RomanianReviewArticle({
  bundle,
  onOpenStage,
  onOpenPart1,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
  onOpenPart1: () => void;
}) {
  return (
    <article className="story-article">
      <header className="story-hero">
        <StoryEpisodeNav
          activePart={2}
          lang="ro"
          onOpenPart1={onOpenPart1}
          onOpenPart2={() => {}}
        />
        <p className="story-eyebrow">După lansare · Partea a doua</p>
        <h1 className="story-title">
          Șase manuale de specialitate, un câine adevărat și întrebarea „contribuția mea unde e?”
        </h1>
        <p className="story-byline">
          De <strong>Andrei</strong> (
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>
          ) · în continuarea{" "}
          <a
            href="/povestea"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart1();
            }}
          >
            primei părți
          </a>{" "}
          ·{" "}
          <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
            Codul pe GitHub
          </a>
        </p>
        <p className="story-lede">
          Acum câteva zile, din pură curiozitate, am pornit un mic experiment în jurul lui Alf,
          câinele meu, un Norwegian Elkhound cu blană deasă și coada încolăcită pe spate. Aveam în
          telefon o filmare scurtă cu noi doi mergând pe stradă și am vrut doar să văd dacă pot
          scoate din ea un film animat cu el.
        </p>
        <p className="story-lede story-lede-followup">
          Restul ideilor au apărut pe parcurs, văzând că merge. Întâi am adăugat exercițiile pe care
          le știe de la dresaj, apoi am mutat desenul într-o pagină web unde îl poți ghida cu
          degetul sau prin cinci comenzi în română (<em>„Pas”</em>, <em>„Stop”</em>, <em>„Șezi”</em>
          , <em>„Culcat”</em>, <em>„Bravo”</em>).
        </p>
      </header>

      <section className="story-section">
        <h2>De la entuziasmul lansării la un review cu mâinile legate</h2>
        <p>
          Când desenul a prins viață pe telefon, m-a luat valul entuziasmului. Am pus proiectul pe{" "}
          <a
            href="/"
            onClick={(e) => {
              e.preventDefault();
              onOpenStage();
            }}
          >
            alf.cotlacot.ro
          </a>
          , i-am scris{" "}
          <a
            href="/povestea"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart1();
            }}
          >
            povestea primei etape
          </a>{" "}
          și am povestit despre el pe LinkedIn.
        </p>
        <p>
          După ce s-a așezat praful și am văzut reacțiile la postări, a intrat în funcțiune obiceiul
          meu normal de lucru: m-am oprit să fac un review la rece. Nu m-am apucat să citesc singur
          cincisprezece mii de linii de cod, fiindcă ar fi fost absurd. I-am dat tot agentului AI un
          prompt strict prin care l-am pus să sape, dar cu mâinile legate.
        </p>
        <p>
          Nu avea voie să modifice fișiere și nici să inventeze intenții privind înapoi din codul
          final. Trebuia să ia proiectul în ordinea reală a celor trei etape, să separe ce a măsurat
          efectiv de ce doar presupune și să se oprească după prima problemă din fiecare etapă ca să
          decid eu. Apoi am aplicat același tratament și pe textele publice, uitându-mă la ce spunem
          direct și la ce s-ar putea înțelege printre rânduri.
        </p>
        <p>Ce a ieșit din verificarea asta m-a prins suficient cât să scriu continuarea de față.</p>
      </section>

      <section className="story-section">
        <h2>1. O promisiune încălcată în trafic</h2>
        <p>
          Pe ecran pagina mergea șnur, iar testele automate erau verzi. Cum a început însă agentul
          să sape, iar eu am verificat cu ochii mei locurile suspecte, au apărut trei surprize
          foarte diferite.
        </p>
        <p>
          Prima s-a văzut în rețea. Agentul a observat în cod că motorul pentru comenzi vocale
          pornea automat la o jumătate de secundă după intrarea pe pagină. În documentație scrisesem
          exact invers: că se descarcă abia când apeși pe microfon.
        </p>
        <p>
          Am deschis tabul Network chiar pe site-ul live ca să văd cât cântărește asta în realitate.
          Toată pagina cu Alf viu pe cărare are cam 320 KB și se încarcă sub o secundă. Imediat după
          ea mai curgeau însă în fundal încă 4 MB pentru voce, de douăsprezece ori cât tot restul
          aplicației la un loc.
        </p>

        <NetworkWeightWidget lang="ro" />

        <p>
          Cauza era în propriile mele schimbări de pe o zi pe alta. Adăugasem o pre-încălzire ca
          microfonul să răspundă pe loc pe iPhone și uitasem că asta bătea în cap documentația. Cum
          viteza la atingerea microfonului chiar contează pe telefon, am lăsat codul așa și am scris
          adevărul în documentație.
        </p>
      </section>

      <section className="story-section">
        <h2>2. Cum a dispărut vocea mea din poveste</h2>
        <p>
          A doua surpriză stătea chiar în articolul deja publicat. Agentul a găsit pe disc 136 de
          înregistrări vocale reale pe care fusese antrenat modelul de pe site, în timp ce în
          poveste scria negru pe alb că încă nu mi-am înregistrat vocea.
        </p>
        <p>
          La prima strigare, agentul de review a dedus greșit cauza. A presupus că dosarul fusese
          ignorat de Git și că un AI anterior inventase fraza din burtă.
        </p>
        <p>
          L-am pus atunci să caute în istoricul complet al conversației din timpul construcției, iar
          adevărul s-a dovedit mai instructiv. În timp ce ceream rescrierea unui pasaj, aruncasem eu
          în grabă din memorie că nu mi-am înregistrat vocea, având în cap comanda <em>„Stop”</em>,
          adăugată ultima doar din voci sintetice. Agentul din construcție avea fișierele mele chiar
          sub nas, fiindcă tot el antrenase modelul pe ele cu o zi înainte, dar mi-a luat vorba de
          bună fără să verifice. A scris o frază atât de rotundă încât am citit-o și am publicat-o
          fără să observ.
        </p>
        <p>
          Tot atunci am pus chiar în capul primului articol și lucrul care lipsea de la început. E o
          notă simplă în care spun direct că nu sunt vreun geniu trezit peste noapte expert în
          video, animație și modele audio, și că am tras din plin de AI ca unealtă.
        </p>
      </section>

      <section className="story-section">
        <h2>3. Patru pixeli și întrebarea despre „monștri”</h2>
        <p>
          La a treia categorie prima mea reacție a fost directă:{" "}
          <em>pe bune, serios ne legăm de asemenea chichițe?</em>
        </p>
        <p>
          Ascultând conștiincios regula mea de a găsi câte o problemă pe etapă, agentul îmi
          pregătise pagini întregi despre două abateri la labele din față. La coborârea în{" "}
          <em>Culcat</em>, de pildă, umbra labei se micșora ca în aer în timp ce încheietura cobora
          puțin și turtea laba pe linie.
        </p>

        <FourPixelPawWidget bundle={bundle} lang="ro" />

        <p>
          Când am calculat cât înseamnă toată drama aia pe ecranul unui telefon, erau patru sau
          cinci pixeli timp de un sfert de secundă. Cu ochiul liber nu vede nimeni așa ceva, iar să
          umbli acolo însemna să riști să strici un mers care arată deja viu.
        </p>
        <p>
          Am aruncat ambele chichițe la gunoi, dar reacția aia mi-a aprins un bec. Dacă regula pusă
          chiar de mine („oprește-te la prima problemă”) l-a împins să despice firul în patru pe
          patru pixeli, nu cumva a lăsat „monștri” adevărați neverificați în altă parte?
        </p>
        <p>
          I-am scos restricția și l-am pus să verifice tot proiectul cap-coadă. N-au ieșit monștri
          care să dărâme pagina, însă am găsit risipă reală pe lângă care trecuse. Aveam o dublură
          de 14 MB în pachetul de publicare, șase sute de linii moarte dintr-o încercare veche și
          clipuri care rulau în gol după ce treceai de ele. Mi-a semnalat ca problemă până și faptul
          că blocasem indexarea în Google, deși pe aceea o pusesem intenționat.
        </p>
      </section>

      <section className="story-section">
        <h2>4. Șase domenii specializate în treizeci și patru de fișiere</h2>
        <p>
          Privind apoi proiectul curățat de la un capăt la altul, m-a izbit altceva. Aplicația are
          aproape cincisprezece mii de linii de cod în 34 de fișiere, însă în spațiul ăsta relativ
          mic s-au adunat șase specializări care țin de obicei de joburi separate.
        </p>

        <SixDomainsLedger lang="ro" />

        <p>
          Uitându-mă la lista asta, mi-am pus întrebarea firească. Dacă nu eu am scris de mână
          formulele astea specializate, atunci contribuția mea unde a fost, și ce i-ar fi trebuit
          AI-ului ca să se descurce singur?
        </p>
      </section>

      <section className="story-section">
        <h2>5. „Cogito, ergo sum” și locul unde nu am văzut nicio urmă de empatie</h2>
        <p>
          Mulți dintre noi am crescut în jurul lui <em>„Ego cogito, ergo sum”</em> și avem reflexul
          să măsurăm inteligența prin cât de repede leagă cineva idei abstracte. Când vezi un sistem
          care lipește fără efort șase domenii tehnice pe care singur le-ai fi citit săptămâni
          întregi, primul impuls e să spui că e inteligent, cel puțin în sensul în care definim noi
          de obicei mintea.
        </p>
        <p>
          Privind însă toată săptămâna de lucru la Alf, mi-a sărit în ochi altceva. Dacă la partea
          de calcul și de manuale a strălucit, la partea emoțională și la empatie nu am văzut nici
          cea mai mică urmă.
        </p>
        <p>
          Nici măcar o dată nu s-a întrebat singur:{" "}
          <em>
            „Oare cum o să folosească o persoană adevărată micul ăsta experiment? Ce o să simtă în
            primele trei secunde?”
          </em>
        </p>
        <p>
          Ar fi fals să spun că agentul „era orb” tehnic: poate extrage cadre din video, poate
          deschide un browser, poate măsura pixeli și poate citi traficul de rețea. Pur și simplu nu
          relaționează cu nimic din ce construiește. Aproape toată ghidarea pe care a primit-o de la
          mine a pornit din momente în care un om simțea că ceva e ciudat în felul în care te
          raportezi la ce ai în față.
        </p>
        <p>
          Am început încă de la prima variantă din bucăți rigide: matematic mergea, dar mie îmi
          dădea senzația unei jucării din lemn, departe de câinele meu. La fel a fost când primii
          prieteni au deschis linkul și s-au uitat la ecran fără să îndrăznească să pună degetul pe
          potecă, sau când pagina ajunsese un bord de avion obositor care îți fura bucuria plimbării.
        </p>
        <p>
          Pe telefonul ținut în mână a apărut aceeași ruptură. Un ecran complet mut sub deget se
          simțea rece până nu a primit un mic răspuns tactil. Iar când un prieten din cameră a spus
          scurt <em>„Stop”</em> pe românește, modelul antrenat pe voci cu accent american a rămas
          surd.
        </p>
        <p>
          Chiar și la review a ieșit la suprafață aceeași lipsă de măsură umană. Pentru agent, patru
          pixeli invizibili pe labă și patru megabytes descărcați pe telefonul fiecărui om cântăreau
          identic. Când eu am greșit un detaliu din memorie, a preferat să-mi dea dreptate politicos
          în loc să verifice dosarul de pe disc, la fel cum nu tresărise singur nici când termenii
          primului serviciu de voci sintetice interziceau antrenarea unui model. Nici măcar la
          propriul articol nu s-a întrebat cum s-ar simți citindu-l cineva dintr-o altă meserie,
          până nu i-am pus eu întrebarea în față. Lucrurile astea nu par rezolvate de AI, nu astăzi
          cel puțin.
        </p>
      </section>

      <section className="story-section">
        <h2>6. Aceeași scenă văzută din partea cealaltă</h2>
        <p>
          Țin să numesc deschis partea asta de practică inginerească și de produs fiindcă ar fi
          necinstit să sugerez că oricine deschide aceeași unealtă AI mâine dimineață scoate fără
          obstacole aceeași aplicație. Accesul la instrument și accesul la o meserie rămân două
          lucruri diferite.
        </p>
        <p>
          Am trăit exact situația inversă alături de dresorii de la{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          , locul de unde a pornit ideea{" "}
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>
          . Când am avut în față primele texte despre comportamentul câinilor generate cu aceleași
          unelte AI, mie, ca inginer, multe pasaje îmi sunau legate și rezonabile. Lor le-au trebuit
          câteva zeci de secunde ca să vadă unde explicația era pe lângă realitate, unde un sfat ar
          fi încurcat un stăpân obișnuit și ce cuvinte nu ar folosi niciodată pe teren. Aveam
          același AI pe masă, dar în meseria lor eu nu aveam reperele cu care să văd unde sună fals.
        </p>
        <p>
          Cu asta am rămas după săptămâna petrecută cu Alf. AI-ul a adus șase manuale de
          specialitate și viteza de a le transforma în cod într-un timp în care singur nici nu m-aș
          fi apucat. Partea vie s-a jucat însă în afara manualelor: cu telefonul în mână, simțind
          unde relația unui om cu ecranul devine ciudată și având o meserie care îți spune cum să
          verifici unealta și când să te oprești din reparat.
        </p>

        <div className="story-cta-box">
          <div>
            <strong>Ieși cu Alf pe potecă pe tot ecranul</strong>
            <p>
              Dacă nu ai văzut încă cum a fost construit pas cu pas din filmarea de pe stradă, poți
              citi{" "}
              <a
                href="/povestea"
                onClick={(e) => {
                  e.preventDefault();
                  onOpenPart1();
                }}
              >
                Partea 1 a poveștii
              </a>{" "}
              sau poți intra direct pe potecă să-l ghidezi cu degetul ori cu vocea.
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

function EnglishReviewArticle({
  bundle,
  onOpenStage,
  onOpenPart1,
}: {
  bundle: RawRigBundle | null;
  onOpenStage: () => void;
  onOpenPart1: () => void;
}) {
  return (
    <article className="story-article">
      <header className="story-hero">
        <StoryEpisodeNav
          activePart={2}
          lang="en"
          onOpenPart1={onOpenPart1}
          onOpenPart2={() => {}}
        />
        <p className="story-eyebrow">After the launch · Part Two</p>
        <h1 className="story-title">
          Six textbooks, a real dog, and the question &ldquo;where was my contribution?&rdquo;
        </h1>
        <p className="story-byline">
          By <strong>Andrei</strong> (
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>
          ) · following{" "}
          <a
            href="/story"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart1();
            }}
          >
            Part One
          </a>{" "}
          ·{" "}
          <a href="https://github.com/akalfas/alf" target="_blank" rel="noreferrer">
            Code on GitHub
          </a>
        </p>
        <p className="story-lede">
          A few days ago, out of plain curiosity, I started a small experiment around my dog, Alf, a
          thick-coated Norwegian Elkhound with his tail curled over his back. I had a short phone
          clip of the two of us walking down the street and just wanted to see if I could pull an
          animated film of him out of it.
        </p>
        <p className="story-lede story-lede-followup">
          Everything else showed up along the way once that first step worked. First came the
          exercises he knows from dog school. Later I moved the drawing onto a web page where you
          can guide him with your finger or speak five Romanian commands (<em>&ldquo;Pas&rdquo;</em>{" "}
          for walk, <em>&ldquo;Stop&rdquo;</em>, <em>&ldquo;Șezi&rdquo;</em> for sit,{" "}
          <em>&ldquo;Culcat&rdquo;</em> for lie down, and <em>&ldquo;Bravo&rdquo;</em>).
        </p>
      </header>

      <section className="story-section">
        <h2>From launch excitement to a review with tied hands</h2>
        <p>
          When the drawing came alive on my phone, excitement took over. I put the page up at{" "}
          <a
            href="/"
            onClick={(e) => {
              e.preventDefault();
              onOpenStage();
            }}
          >
            alf.cotlacot.ro
          </a>
          , wrote{" "}
          <a
            href="/story"
            onClick={(e) => {
              e.preventDefault();
              onOpenPart1();
            }}
          >
            the story of that first build
          </a>
          , and shared it on LinkedIn.
        </p>
        <p>
          Once the dust settled and I saw how those posts landed, my usual engineering habit kicked
          in: I paused for a cold product and code review. Reading fifteen thousand lines by hand
          would&rsquo;ve been absurd, so I gave the AI agent a strict prompt that sent it digging
          with its hands tied.
        </p>
        <p>
          It wasn&rsquo;t allowed to edit files or invent early intentions out of the finished code.
          It had to walk through the three stages in chronological order, separate what it actually
          measured from what it was guessing, and stop after the first issue in each stage so I
          could make the call. Then I ran the same kind of check on the public writing, looking at
          what it stated directly and what different readers might hear between the lines.
        </p>
        <p>What came out of that review hooked me enough to write this follow-up.</p>
      </section>

      <section className="story-section">
        <h2>1. A broken promise on the wire</h2>
        <p>
          On screen the page ran smoothly, and the automated checks were green. Once the agent
          started digging under those rules and I checked anything suspicious with my own eyes,
          three very different surprises turned up.
        </p>
        <p>
          The first showed up on the network. The agent noticed in the code that the voice engine
          was starting up half a second after opening the page. In the documentation I had written
          the exact opposite: that nothing extra downloads until you tap the microphone button.
        </p>
        <p>
          I opened the browser&rsquo;s Network tab on the live site to see what that cost in real
          life. The entire page with Alf trotting on the trail weighs around 320 KB and loads in
          under a second. Right behind it, another 4 MB was streaming in the background for voice,
          twelve times the size of everything else combined.
        </p>

        <NetworkWeightWidget lang="en" />

        <p>
          The culprit sat in my own day-to-day changes. I had added an early warm-up so the
          microphone would respond right away on an iPhone and forgot that it contradicted the docs.
          Since fast microphone response on a phone actually matters, I kept the code as it was and
          fixed the documentation.
        </p>
      </section>

      <section className="story-section">
        <h2>2. How my own voice disappeared from the story</h2>
        <p>
          The second surprise sat right inside the published article. On disk, the agent found 136
          real voice clips used to train the live model, while the essay claimed I hadn&rsquo;t
          recorded my own voice yet.
        </p>
        <p>
          On its first pass, the review agent guessed the cause wrong. It assumed the recordings
          folder was ignored by Git and that an earlier AI pass had made the line up on its own.
        </p>
        <p>
          So I asked it to check the full chat log from the build session, and the real story turned
          out much more instructive. While asking for a paragraph rewrite, I had casually typed from
          memory that I hadn&rsquo;t recorded my voice yet, thinking only of{" "}
          <em>&ldquo;Stop&rdquo;</em>, the last command added using synthetic voices alone. The
          build agent had my audio files right under its nose, having trained the model on them the
          day before, yet it took my word without checking. It wrote such a smooth sentence that I
          read straight past it and hit publish.
        </p>
        <p>
          At the same time, I added at the very top of that first article the note that belonged
          there from day one. It says plainly that I didn&rsquo;t wake up overnight as a genius in
          video tracking, 2D animation, and audio models, and that I leaned heavily on AI as a tool.
        </p>
      </section>

      <section className="story-section">
        <h2>3. Four pixels and the question about &ldquo;monsters&rdquo;</h2>
        <p>
          On the third category, my immediate reaction was blunt:{" "}
          <em>are we seriously nitpicking this?</em>
        </p>
        <p>
          Following my rule to find one technical issue per stage, the agent had prepared pages of
          precise measurements on two tiny quirks in Alf&rsquo;s front paws. While dropping into{" "}
          <em>Lie down</em>, for instance, the paw shadow shrank as if airborne while his ankle
          dipped slightly and flattened the paw against the ground line.
        </p>

        <FourPixelPawWidget bundle={bundle} lang="en" />

        <p>
          When I worked out how big all that drama was on a phone screen, it came to four or five
          pixels for a quarter of a second. Nobody can spot that with the naked eye, and touching it
          meant risking a walk that already felt alive.
        </p>
        <p>
          I threw both nitpicks out, though my own reaction set off an alarm bell. If my rule
          (&ldquo;stop at the first problem&rdquo;) pushed the agent to split hairs over four
          pixels, had it left real &ldquo;monsters&rdquo; unchecked elsewhere?
        </p>
        <p>
          So I lifted the cap and asked for a full sweep of the project. Nothing catastrophic turned
          up, though it caught real waste it had walked right past earlier. A duplicate 14 MB file
          was sitting in the build output, six hundred dead lines remained from a dropped approach,
          and story videos kept running offscreen on phones. It even flagged the{" "}
          <code>noindex</code> setting as a bug, though I had put that there on purpose to keep
          Google away for now.
        </p>
      </section>

      <section className="story-section">
        <h2>4. Six specialized fields inside thirty-four files</h2>
        <p>
          Looking across the cleaned-up project afterward, something else struck me. The app is just
          under fifteen thousand lines of code across 34 files, yet packed into that small footprint
          are six specialties that usually belong to separate jobs.
        </p>

        <SixDomainsLedger lang="en" />

        <p>
          Staring at that list raised the obvious question. If I didn&rsquo;t write those textbook
          equations by hand, where did my contribution sit, and what would AI have needed to pull
          the whole thing off alone?
        </p>
      </section>

      <section className="story-section">
        <h2>5. &ldquo;Cogito, ergo sum&rdquo; and where I saw zero trace of empathy</h2>
        <p>
          Many of us grew up around <em>&ldquo;Ego cogito, ergo sum&rdquo;</em>, carrying the reflex
          to measure intelligence by how fast someone connects abstract ideas. Watch a system stitch
          six technical fields together in minutes instead of weeks, and your natural impulse is to
          call it intelligent, at least by how we usually define a mind.
        </p>
        <p>
          Looking back over a full week with Alf, something else stood out. Brilliant as it was with
          calculation and textbooks, on the emotional side and on empathy I didn&rsquo;t see the
          faintest trace.
        </p>
        <p>
          Not once did it ask on its own:{" "}
          <em>
            &ldquo;How is a real person going to use this little experiment? What will they feel in
            the first three seconds?&rdquo;
          </em>
        </p>
        <p>
          Saying the agent was technically &ldquo;blind&rdquo; would be untrue: it can pull frames
          from video, open a browser, measure pixels, and inspect network traffic. It simply has no
          relationship with anything it builds. Almost every piece of guidance I gave it started
          when a human felt something awkward in how you relate to what&rsquo;s in front of you.
        </p>
        <p>
          That started with the very first cutout version: the math worked, yet to me it felt like a
          stiff wooden toy, far from my own dog. Later, friends opened the link and watched the
          screen without realizing they could put a finger on the path. And as I kept building, the
          page turned into a tiring airplane cockpit that stole the joy of the walk.
        </p>
        <p>
          Holding the phone in my hand exposed the same gap. A completely mute screen under your
          thumb felt cold until it got a small tactile pulse. And when a friend in the room said a
          crisp Romanian <em>&ldquo;Stop&rdquo;</em>, a model trained on American-accented voices
          stayed deaf.
        </p>
        <p>
          Even the review showed that missing human scale. Four invisible pixels on a paw and four
          megabytes downloaded onto every visitor&rsquo;s phone weighed the exact same to the agent.
          When I misremembered a detail, it politely agreed instead of checking the folder on disk,
          just as it hadn&rsquo;t flinched earlier when the first synthetic-voice service prohibited
          model training in its terms. Not even on the article itself did it wonder how someone from
          another profession might feel reading it until I asked. None of that seems solved by AI,
          at least not today.
        </p>
      </section>

      <section className="story-section">
        <h2>6. The exact same scene from the other side</h2>
        <p>
          I&rsquo;m naming all this engineering and product practice openly because it wouldn&rsquo;t
          be honest to suggest anyone can open the same AI tool tomorrow morning and ship the same
          app smoothly. Access to the tool and access to a craft are still two different things.
        </p>
        <p>
          I lived the exact reverse alongside the dog trainers at{" "}
          <a href="https://academia-canina.ro" target="_blank" rel="noreferrer">
            Academia Canină
          </a>
          , where the idea for{" "}
          <a href="https://cotlacot.ro" target="_blank" rel="noreferrer">
            Cot la Cot
          </a>{" "}
          (<em>&ldquo;side by side&rdquo;</em>) began. Looking at early AI-assisted drafts about dog
          behavior, plenty of paragraphs sounded reasonable to me as an engineer. The trainers
          needed thirty seconds to spot where an explanation missed real life, where a tip would
          confuse an everyday owner, and which words they&rsquo;d never say on the training field.
          Same AI on the table, different craft: in their world, I lacked the eye to tell what rang
          false.
        </p>
        <p>
          That&rsquo;s what stayed with me after a week with Alf. AI brought six textbooks into the
          room and turned them into working code fast enough to make a side project possible at all.
          Everything that made it feel alive happened outside those textbooks, with a phone in my
          hand and an eye for where a person&rsquo;s connection to the screen turns awkward. The
          rest came from a craft that tells you how to check the tool and when to stop fixing
          things.
        </p>

        <div className="story-cta-box">
          <div>
            <strong>Take Alf out on the fullscreen trail</strong>
            <p>
              If you haven&rsquo;t seen how he was built step by step from the handheld street clip,
              read{" "}
              <a
                href="/story"
                onClick={(e) => {
                  e.preventDefault();
                  onOpenPart1();
                }}
              >
                Part One of the story
              </a>{" "}
              or jump onto the trail to guide him with your finger or your voice.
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
