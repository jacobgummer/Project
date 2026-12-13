// --- PACKAGES ---
#import "@preview/curryst:0.6.0": prooftree
#import "@preview/ctheorems:1.1.3": *

// --- GLOBAL DEFINITIONS ---

// We define 'cal' here so it is exported to files importing this setup.
// This makes the caligraphic font identical to the ones used in the (SaT) lecture notes.
#let cal(body) = text(font: "New Computer Modern Math", math.cal(math.bold(body)))

// Default fonts.
#let def_font = "Linux Libertine"
#let def_math_font = "TeX Gyre Schola Math"
#let def_code_font = "Cascadia Code"

// --- DOCUMENT SETUP (Preamble) ---
#let project(title: "", authors: (), email: none, date: none, columns: 1, body) = {
  set document(author: authors, title: title)
  set page(paper: "a4", numbering: "1", margin: 2cm, columns: columns)
  set text(font: def_font, lang: "en", size: 12pt)
  show raw.where(block: true): set text(1em / 0.8)
  show raw: set text(font: def_code_font, 1em / 0.89)

  show math.equation: set text(font: def_math_font)

  show math.equation.where(block: true): set block(above: 1.5em, below: 1.5em)
  set par(leading: 0.8em, first-line-indent: 1em, justify: true)

  // Figure captions: left-aligned (and justified via the global par rule above).
  show figure.caption: set align(left)

  // Customize Lists
  // set list(marker: ([*.*], "--", "o"))

  // Plain numbering ("1.2") so references read "Section 1.2" with no trailing space;
  // the gap between number and title is added only in the heading itself.
  set heading(numbering: "1.1")
  show heading: it => {
    if it.numbering == none { it } else {
      block(counter(heading).display(it.numbering) + h(0.75em) + it.body)
    }
  }

  // Title Block (floats over all columns, so it works with columns: 1 or 2)
  place(top + center, float: true, scope: "parent", clearance: 1em)[
    #set align(center)
    #v(4em, weak: false)
    #block(text( 1.75em, text(font: "New Computer Modern", title)))
    #v(2.5em, weak: true)
    #if type(authors) == array { text(blue)[#authors.join(", ")] } else { text(font: "New Computer Modern")[#authors] }
    #if email != none { linebreak(); raw(email) }
    #v(1.5em, weak: true)
    #if date != none { text(date) } else { datetime.today().display("[month repr:long] [day padding:none], [year]") }
    #v(2em, weak: true)
  ]

  show: thmrules
  body
}

#let theorem = thmbox(
  "thm", // <--- Shared ID
  "Theorem", 
  base_level: 1, 
  titlefmt: strong, 
  namefmt: x => [(#text(weight: "bold", x))],
  fill: rgb("#add8e6")
  
)

#let lemma = thmbox(
  "thm", // <--- Same Shared ID
  "Lemma", 
  titlefmt: strong, 
  namefmt: x => [(#text(weight: "bold", x))],
  fill: rgb("#FFF9BE")
)

#let definition = thmbox(
  "thm", // <--- Same Shared ID
  "Definition", 
  namefmt: x => [(#text(weight: "bold", x))],
  
)

// Corollary can still use base: "thm" or just use the same ID
#let corollary = thmplain("thm", "Corollary", titlefmt: strong)

#let proof = thmproof(
  "proof",
  "Proof",
  titlefmt: smallcaps,
  namefmt: smallcaps,
  inset: (left: 0.0em)
)

#let judgement(a, b, c) = $lr(chevron.l #h(0.05em) #a, #b chevron.r) arrow.b #c$
#let evalsto = $arrow.b$
#let numeral(n) = $overline(#n)$

#let rulename(name) = smallcaps(text(font: "New Computer Modern")[#name])

// A derivation tree with the rule name on the right.
// Usage: ndrule(rule_name, premise1, premise2, ..., conclusion)
#let ndrule(label-text, ..args) = rule(
  label: text(size: 0.8em, rulename(label-text)), 
  ..args
)


#let task(title, count) = {
  // Update the counter to (count - 1) so the next heading call becomes 'count'
  counter(heading).update(count - 1)
  heading(level: 1, outlined: true)[#title]
}

// A helper to ensure consistent baseline depth (strut)
#let descender-strut = box(width: 0pt, text(fill: rgb(255, 255, 255, 0))[])

#let dtree(name, ..args) = {
  let parts = args.pos()
  let conclusion = math.display(parts.last() + descender-strut)
  let premises = parts.slice(0, -1).map(math.display)
  
  let premises_ = if premises.len() > 0 {
    // FIX: Use a stack container instead of .join()
    // This allows us to control the vertical alignment of the row.
    box(
      stack(
        dir: ltr,          // Horizontal layout
        spacing: 2em,      // Space between premises
        // Force every premise to sit at the bottom of the stack
        ..premises.map(p => align(bottom, p)) 
      )
    )
  } else {
    // do nothing
  }

  let premises-padded = pad(top: 0.5em, bottom: 0.5em, premises_)
  let conclusion-padded = pad(top: 0.5em, bottom: 0.6em, conclusion)

  text(size: 0.8em, rulename(name))
  h(0.15em)
  math.frac(premises-padded, conclusion-padded)
}

#let dtreecond(name, cond, ..args) = {
  let parts = args.pos()
  let conclusion = math.display(parts.last() + descender-strut)
  let premises = parts.slice(0, -1).map(math.display)
  let c = cond
  
  let premises_ = if premises.len() > 0 {
    // FIX: Use a stack container instead of .join()
    // This allows us to control the vertical alignment of the row.
    box(
      stack(
        dir: ltr,          // Horizontal layout
        spacing: 2em,      // Space between premises
        // Force every premise to sit at the bottom of the stack
        ..premises.map(p => align(bottom, p)) 
      )
    )
  } else {
    // do nothing
  }

  let premises-padded = pad(top: 0.5em, bottom: 0.5em, premises_)
  let conclusion-padded = pad(top: 0.5em, bottom: 0.6em, conclusion)

  text(size: 0.8em, rulename(name))
  h(0.15em)
  math.frac(premises-padded, conclusion-padded)
  h(0.15em)
  $lr((#c))$
}

#let noline(top, bottom) = {
  pad(box(
    stack(
      dir: ttb, 
      spacing: 0.7em, 
      align(center, pad(text(size: 0.9em, weight: "black", top))), 
      // Strut ensures we have at least 'y' depth
      align(center, bottom + descender-strut)
    ),
    baseline: 0% 
  ))
}

#let thinn = h(0.1em)

// Text written inside quotations marks ("") in math fields is written with the default font.
#let mtext(txt) = $text(font: #def_font, #txt)$
#let theta = $text(font: "New Computer Modern Math", theta)$
#let alpha = $text(font: "New Computer Modern Math", alpha)$

// --- IMP Language Macros ---
#let IMPWhile(c, b) = $bold("while") #h(0.35em) #c #h(0.35em) bold("do") #h(0.35em) #b$
#let IMPRepeat(c, b) = $bold("repeat") #h(0.35em) #c #h(0.35em) bold("until") #h(0.35em) #b$
#let IMPIf(b, c1, c2) = $bold("if") #h(0.35em) #b #h(0.35em) bold("then") #h(0.35em) #c1 #h(0.35em) bold("else") #h(0.35em) #c2$
#let IMPSeq(c1, c2) = $#c1 ; #h(0.35em) #c2$
#let IMPSkip = $bold("skip")$
#let IMPAssignment(x, e) = $#x := #e$

// ->*
#let mstep = {
  // Wrap the symbols in a box so they don't split
  box($->#h(-0.05em)#move(dy: -0.15em, text(size: 0.7em, $ast.basic$))$ )
  // Add a standard thick math space that allows line breaks after it
  h(0.3em, weak: true)
}

#let assertion(cond, note: none) = {
  text(fill: rgb(0, 0, 255), 
    $lr({#cond}) #if note != none [$dagger$ #h(0.0pt) #note]$
  )
}


#let indent = h(2em)

#let lmath(..lines) = {
  // Prepends '&' to every line and joins them with a backslash
  let joined = lines.pos().map(l => $& #l$).join($ \ $)
  math.equation(block: true, joined)
}

#let indented(..lines) = {
  let all_lines = lines.pos().flatten()
  all_lines.map(l => $& #indent #l$).join($ \ $)
}

#let SSS = $cal(S)#h(-0.12em)cal(S)$
#let CC = $cal(C)$
#let TT = $cal(T)$
#let SS = $cal(S)$
#let EE = $cal(E)$
#let WW = $cal(W)$
#let HH = $cal(H)$
#let BB = $cal(B)$
#let UU = $cal(U)$


#let horzfrac(a, b) = $frac(#a, #b, style: "horizontal")$
#let nicefrac(a, b) = $frac(#a, #b, style: "skewed")$


#let whileb = $bold("while")$
#let dob = $bold("do")$
#let while_loop(cond, ..body) = {
  $whileb #cond dob \ #indented(..body)$
}

#let if_command(cond, then_clause, else_clause) = {
  $ifb #cond thenb \ #indented(then_clause) \
   & elseb \ #indented(else_clause)$
}

#let val = $tack.rr$
#let hoaretrip(a, c, b) = ${#a} thin #c thin {#b}$

// #let TT = $bold("true")$
// #let FF = $bold("false")$
#let trueb = $bold("true")$
#let falseb = $bold("false")$

#let imprule(name, ..args) = $rulename(#name) : #dtree("", ..args)$

#let neg(x) = $not #h(0em) #x$

#let mforall = $forall #h(-0.1em)$

#let ifb = $bold("if")$
#let thenb = $bold("then")$
#let elseb = $bold("else")$
#let intb = $bold("int")$
#let realb = $bold("real")$
#let caseb = $bold("case")$
#let ofb = $bold("of")$
#let boolb = $bold("bool")$
#let minb = $bold("min")$
#let recb = $bold("rec")$
#let inlb = $bold("inl")$
#let inrb = $bold("inr")$
#let skipb = $bold("skip")$
#let timesb = $bold("times")$
#let runb = $bold("run")$
#let varb = $bold("var")$
#let letb = $bold("let")$
#let inb = $bold("in")$
#let ctxt = $Gamma$
#let subst(a, b) = $horzfrac(#a, #b)$

#let funmin(x, t0, t1) = $minb #x >= #t0. thin thin #t1$
#let funrec(x, t0) = $recb #x.  thin #t0$
#let funlam(x, t0) = $lambda #h(-0.1em) #x. thick #t0$
#let funcase(t0, ..t1) = {
  let t_1 = t1.pos().join([, ])
  $bold("case") #h(0.35em) #t0 #h(0.35em) bold("of") #h(0.35em) #t_1$
}

#let ST = $cal(S)cal(T)$
#let CT = $cal(C)cal(T)$

#let tauhat = $hat(tau)$
#let Gamhat = $hat(Gamma)$
#let eqdot = $thin accent(eq, dot) thin$
#let eqdotdone = $eqdot^(#h(-0.3em)checkmark)$
#let uvar(i) = $#rect(
  stroke: 0.3pt + black, 
  inset: (x: 2pt, y: 0.6pt), 
  outset: (x: 0pt, y: 1pt), 
  text(size: 0.8em, $#i$)
)$
#let nextuvar(i) = $bar.v^(#text(size: 0.8em, $#i$))$
#let rtack(i) = math.class("relation", {
  $tack$
  move(
    dx: 0.03em,
    dy: -0.35em, 
    text(size: 0.65em, $#i$)
  )
})

#let def = $equiv^(#text(size: 0.7em)[def])$

#let sembrackets(x) = $lr(bracket.l.stroked #x bracket.r.stroked)$
#let denoteA(a) = $cal(A) sembrackets(#a)$
#let denoteB(b) = $cal(B) sembrackets(#b)$
#let denoteC(c) = $cal(C) sembrackets(#c)$

#let denoteSeq(sigma, c0, c1, sigma1) = $funlam(#sigma, (denoteC(#c0)#sigma star funlam(#sigma1, denoteC(c1)#sigma1)))$
#let denoteIf(sigma, b, c0, c1) = $funlam(#sigma, italic("cond")_(Sigma_bot)(denoteB(#b)#sigma, denoteC(#c0)#sigma, denoteC(#c1)#sigma))$
#let assertW(c) = $WW sembrackets(#c)$


#let fix = $italic("fix")$
#let cond = $italic("cond")$
#let first = $italic("first")$
#let fst = $italic("fst")$
#let snd = $italic("snd")$
#let leq = $italic("leq")$

#let gc(..guards) = {
  let gs = guards.pos().join([, #h(0.35em)])
  $ifb #h(0.35em) gs #h(0.35em) bold("fi")$
}
#let ch(..args) = {
  let inside = args.pos().join([, #h(0.15em)])
  $lr(chevron.l inside chevron.r)$
}

#let question_heading(num) = {
  let content = "Question " + num
  heading(numbering: none, depth: 3, content)
}
#let subquestion_heading(letter) = {
  heading(numbering: none, depth: 4, letter + ".")
}

#let vcase = { v(-1.95em) }

#let thick2 = $thick thick$

#let FV = $italic("FV")$
#let BV = $italic("BV")$
#let locs = $italic("locs")$
#let locsl = $locs_L$
#let dom(f) = $mtext("dom") thin #f$
#let inn = $#h(0em) in #h(0em)$

#let ann(c) = $hat(#c)$

#let myexpo(p) = {
  move(
    dx: 0.02em,
    dy: -0.35em,
    text(size: 0.7em, $#p$)
  ) 
}

#let tacke = $rtack(mtext("e"))$
#let tackl = $rtack(mtext("l"))$
#let tackc = $rtack(mtext("c"))$
#let tackp = $rtack(mtext("p"))$
#let ptr(tau) = $bold("ptr")(#tau)$
#let deref(e) = $ast #h(0.0em) #e$
#let var = $bold("var")$

#let squiggly = $arrow.squiggly$
#let bind = $arrow.squiggly$
#let up = $arrow.t$
#let gotob = $bold("goto")$

#let sub(x, y) = $#x"/"#y$

#let wild = $mtext("_")$

#let hatc = $hat(c)$

#let utack = $#move(dy: -0.152em, text(size: 0.83em, $|$)) #h(0em) tack$
#let stack = $#move(dy: -0.152em, text(size: 0.83em, $|$))#move(dy: -0.152em, text(size: 0.83em, $|$)) #h(0em) tack$
#let subtype(a, b) = $#a prec #b$
#let CAST = $#text(font: "DejaVu Sans", "CAST")$
#let cast = $#text(font: "DejaVu Sans", "cast")$
// Prose citation, e.g. "Fontana et al. (2025)". Usage: #citep(<key>) or #citep(<key>, supplement: [p. 4])
#let citep(key, ..args) = cite(key, form: "prose", ..args)
