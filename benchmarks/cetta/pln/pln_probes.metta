;; The capability probes' statements for Patrick Hammer's PLN (trueagi-io/PLN, lib_pln), one case per round.
;; The session imports lib_pln first.
;;
;; - Statements arrive with the harness's (STV s c) renamed (TV s c): PLN reserves STV, with one argument, for a
;;   term's prior.
;; - A rule is a schema over the case; the asked case gets its own instance, stamped with the rule's name, the
;;   disjunct it came from and the case, so instances never share a stamp across cases or disjuncts.
;; - (Implication (And L1 L2) B) is curried, (Implication L1 (Implication L2 B)), as PLN chains one premise at a
;;   time. A certain (Implication (Or L1 L2 ...) B) is split into one implication per disjunct: the same positive branch,
;;   which is the only branch the published library uses (its modus ponens guesses the else-branch).
;; - Term priors (STV term) are the base rates the backend counts from the labelled cases: lib_pln's inversion and
;;   deduction read them, and declares none by default.

!(bind! &pkb (new-space))

(= (pln-conf) 0.99)

(= (curry $a $b)
   (if (== (car-atom $a) And)
       (curry-list (cdr-atom $a) $b)
       (Implication $a $b)))
(= (curry-list $lits $b)
   (if (== (cdr-atom $lits) ())
       (Implication (car-atom $lits) $b)
       (Implication (car-atom $lits) (curry-list (cdr-atom $lits) $b))))

;; the disjuncts of an Or of any arity, nested ones flattened, or the antecedent itself
(= (disjuncts $a)
   (if (== (car-atom $a) Or)
       (disjuncts-list (cdr-atom $a))
       ($a)))
(= (disjuncts-list $parts)
   (if (== $parts ())
       ()
       (append (disjuncts (car-atom $parts)) (disjuncts-list (cdr-atom $parts)))))

(= (stmt-period $s)
   (if (== (cdr-atom $s) ()) (car-atom $s) (stmt-period (cdr-atom $s))))

;; A rule stated with a confidence below 1 has a rate to learn: it keeps its stated truth, and each labelled
;; instance whose antecedent held revises it (pln-learn) by the library's own Truth_Revision, with one unit of
;; evidence (confidence 1/2) for the consequent's value.
(= (pln-rule (: $name (Implication $a $c) (CTV (TV $p $cp) (TV $q $_cq))))
   (let* (($t (stmt-period $c))
          ($conf (if (< $cp 1) $cp (pln-conf)))
          ($parts (disjuncts $a))
          ($_ (collapse (let $d (superpose $parts)
                 (let $link (curry $d $c) (add-atom &pkb (rule-schema ($name $d) $t (stv $p $conf) $link)))))))
      done))
(= (rule-instances $case)
   (match &pkb (rule-schema $stamp $case $tv $link) (Sentence ($link $tv) (($stamp $case)))))

;; a term's prior: (STV (Pred subj case)) for every case
(= (pln-prior $predicate $subject $p)
   (let $conf (pln-conf) (add-atom &self (= (STV ($predicate $subject $case)) (stv $p $conf)))))

(= (pln-fact (: $name $s (TV $v $_c)))
   (let* (($case (stmt-period $s))
          ($conf (pln-conf)))
      (add-atom &pkb (fact $case (Sentence ($s (stv $v $conf)) ($name))))))
(= (pln-add-all $f $items)
   (if (== $items ()) done (let $_ ($f (car-atom $items)) (pln-add-all $f (cdr-atom $items)))))

;; A query's best belief: the one with the highest confidence, the first among equals, as (q s c).
(= (confidence-of ((stv $s $c) $ev)) $c)
(= (best-of $best $rest)
   (if (== $rest ())
       $best
       (let* (($h (car-atom $rest)) ($t (cdr-atom $rest)))
          (best-of (if (> (confidence-of $h) (confidence-of $best)) $h $best) $t))))
(= (pln-answer $beliefs $q)
   (let $cands (collapse (let (Sentence ($term $tv) $ev) (superpose $beliefs)
                            (if (== $term $q) ($tv $ev) (empty))))
      (if (== $cands ())
          (empty)
          (let ((stv $s $c) $ev) (best-of (car-atom $cands) (cdr-atom $cands)) ($q $s $c)))))

;; One round: the case's rule instances and observed facts, derived for `steps` steps. The queues are the
;; library's defaults (tasks 10, beliefs 100), or twice the round's knowledge when that is larger, or the queue
;; floor when one is set (pln-set-queue-floor) and that is larger still.
(= (pln-round $case $queries $steps)
   (let* (($kb (collapse (superpose ((rule-instances $case) (match &pkb (fact $case $s) $s)))))
          ($twice (pln-max (* 2 (length $kb)) (pln-queue-floor)))
          ($tasks-size (pln-max $twice (PLN.Config.TaskQueueSize)))
          ($beliefs-size (pln-max $twice (PLN.Config.BeliefQueueSize)))
          (($tasks $beliefs) (PLN.Derive $kb $kb $steps $tasks-size $beliefs-size)))
      (collapse (let $q (superpose $queries) (pln-answer $beliefs $q)))))
;; Named apart: a second `max` in scope would make every round derive once per pair of definitions.
(= (pln-max $a $b) (if (> $a $b) $a $b))
(= (pln-queue-floor) (let $floors (collapse (match &pkb (queue-floor $n) $n)) (if (== $floors ()) 0 (car-atom $floors))))
(= (pln-set-queue-floor $n) (add-atom &pkb (queue-floor $n)))

(= (pln-learn $name $value)
   (let $schemas (collapse (match &pkb (rule-schema ($name $d) $t $tv $link) (rule-schema ($name $d) $t $tv $link)))
      (pln-revise-all $schemas $value)))
(= (pln-revise-all $schemas $value)
   (if (== $schemas ())
       done
       (let* (((rule-schema $stamp $t $tv $link) (car-atom $schemas))
              ($new (Truth_Revision $tv (stv $value 0.5)))
              ($_ (remove-atom &pkb (rule-schema $stamp $t $tv $link)))
              ($_ (add-atom &pkb (rule-schema $stamp $t $new $link))))
          (pln-revise-all (cdr-atom $schemas) $value))))
(= (pln-rule-truth $name) (collapse (match &pkb (rule-schema ($name $d) $t $tv $link) $tv)))
