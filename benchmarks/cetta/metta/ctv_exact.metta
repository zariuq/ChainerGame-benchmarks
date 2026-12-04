;; Exact posteriors for a knowledge base of two-sided CTV implications over periods.
;;
;; Statements go in as the harness writes them:
;;   (: name (Implication A B) (CTV (STV p 1) (STV q 1)))   P(B | A) = p, P(B | not A) = q
;;   (: name S (STV v 1))                                   S observed (v 1) or not (v 0), or a label
;; A period is live while it is unresolved. Each round:
;;   1. the ground dependency graph is grown from the queries through parents and children (a
;;      statement no rule derives, such as NextPeriod, is a given link, solved against the facts);
;;   2. a depth-first walk from each root makes the parts; children with the smaller subtree come first;
;;      parts the walk finds sharing a node are merged, and only the parts a query is in are solved;
;;   3. a part that is a tree (one rule per node, one body, one positive derived literal) is solved
;;      exactly by normalized messages, one pass up and one down;
;;   4. any other part takes the BDD route on tabled ProbMeTTa: per rule, (ant name B) holds A, and B
;;      is p-likely under (ant name B), q-likely under (naf (ant name B)), for live periods only;
;;      labels of resolved periods and statements no rule derives are facts; BDD variables follow
;;      the walk's order; the part is conditioned on its own evidence. Only the ancestors of the
;;      part's queries and observed nodes enter: every other node is barren and sums out.

;; Before this file, a session imports ProbMeTTa's lib_bdd and its lib_prob with tabling
;; (../backends/session.py, exact_library).

!(bind! &kb (new-space))
!(bind! &g (new-space))

;; ---------------- statements ----------------
(= (head-key $s) ((car-atom $s) (car-atom (cdr-atom $s))))
(= (stmt-period $s)
   (if (== (cdr-atom $s) ()) (car-atom $s) (stmt-period (cdr-atom $s))))
(= (with-period $s $t)
   (if (== (cdr-atom $s) ()) ($t) (cons-atom (car-atom $s) (with-period (cdr-atom $s) $t))))

(= (kb-rule (: $name (Implication $a $c) (CTV (STV $p $_c1) (STV $q $_c2))))
   (let* (($k (head-key $c))
          ($_ (add-atom &kb (ctv $k $name $a $c $p $q))))
      (kb-index-antecedent $a $c)))
;; (ant-ref key literal conclusion) for each literal of each body of the antecedent: the literal and the conclusion
;; keep the rule's variables, so matching a ground node against the literal grounds the conclusion with it.
(= (kb-index-antecedent $a $c)
   (let* (($bodies (antecedent-bodies $a))
          ($_ (collapse (let* (($body (superpose $bodies))
                               ($lits (literals $body))
                               ($l (superpose $lits))
                               ($lit (strip-not $l))
                               ($lk (head-key $lit)))
                           (add-atom &kb (ant-ref $lk $lit $c))))))
      done))
(= (kb-observe (: $name $s (STV $v $_c))) (add-atom &kb (obs $s $v)))
(= (kb-label (: $name $s (STV $v $_c))) (add-atom &kb (lab $s $v)))
(= (kb-resolve $period) (add-atom &kb (resolved $period)))
;; Forget a period: its rules, observations, labels and resolution. For a period no later one reads, such as a
;; hypothetical case asked once; a period whose labels later cases read must be kept.
(= (kb-forget $period)
   (let* (($_ (collapse (match &kb (ctv $k $n $a $c $p $q)
                 (if (== (stmt-period $c) $period) (remove-atom &kb (ctv $k $n $a $c $p $q)) (empty)))))
          ($_ (collapse (match &kb (obs $s $v) (if (== (stmt-period $s) $period) (remove-atom &kb (obs $s $v)) (empty)))))
          ($_ (collapse (match &kb (lab $s $v) (if (== (stmt-period $s) $period) (remove-atom &kb (lab $s $v)) (empty)))))
          ($_ (remove-atom &kb (resolved $period))))
      done))
(= (kb-add-all $f $items)
   (if (== $items ()) done (let $_ ($f (car-atom $items)) (kb-add-all $f (cdr-atom $items)))))

(= (derived? $s)
   (let $k (head-key $s)
      (if (== (collapse (once (match &kb (ctv $k $n $a $c $p $q) $n))) ()) False True)))
(= (resolved? $t) (if (== (collapse (once (match &kb (resolved $t) $t))) ()) False True))

;; ---------------- the round's probabilistic program ----------------
(= (antecedent-bodies $a) (if (== (car-atom $a) Or) (cdr-atom $a) ($a)))
(= (literals $a)
   (if (== (car-atom $a) And) (cdr-atom $a) ($a)))
(= (as-goal $l) (if (== (car-atom $l) Not) (naf (car-atom (cdr-atom $l))) $l))
(= (goals-of $lits)
   (if (== $lits ()) () (cons-atom (as-goal (car-atom $lits)) (goals-of (cdr-atom $lits)))))

;; add-atom stores its argument as written and superpose enumerates its argument as written, so every
;; computed value is bound by let first; ProbMeTTa's ::=> can return no result, so it runs under collapse.
(= (install-rule $name $a $c $p $q)
   (let* (($t (stmt-period $c))
          ($ant (ant $name $c))
          ($bodies (antecedent-bodies $a))
          ($_a (collapse (let $body (superpose $bodies)
                  (let $goals (goals-of (literals $body)) (add-atom &self (rule $ant $goals))))))
          ($_p (collapse (if (> $p 0) (if (< $p 1) (::=> $p $c (, (live $t) $ant)) (=> (, (live $t) $ant) $c)) done)))
          ($_q (collapse (if (> $q 0) (if (< $q 1) (::=> $q $c (, (live $t) (naf $ant))) (=> (, (live $t) (naf $ant)) $c)) done))))
      done))

(= (install-rules!)
   (collapse (match &g (node $x)
      (let $k (head-key $x) (match &kb (ctv $k $name $a $x $p $q) (install-rule $name $a $x $p $q))))))

;; the live periods: those with an observation and no resolution
(= (mark-live-periods!)
   (let $_ (collapse (match &kb (obs $s $v)
              (let $t (stmt-period $s)
                 (if (resolved? $t) (empty) (add-atom-nodup &g (livep $t))))))
      done))
;; the BDD route's facts: live periods, labels of resolved periods, given (underived) observations
(= (install-facts!)
   (let* (($_ (collapse (match &g (livep $t) (fact (live $t)))))
          ($_ (collapse (match &kb (lab $s 1) (fact $s))))
          ($_ (collapse (match &kb (obs $s 1) (if (derived? $s) (empty) (fact $s))))))
      done))

;; ---------------- the ground dependency graph ----------------
;; Parents of a live statement: the derived literals of its rule's antecedent, after every given
;; literal (one no rule derives, such as NextPeriod) is solved against the observed facts.
(= (strip-not $l) (if (== (car-atom $l) Not) (car-atom (cdr-atom $l)) $l))
(= (solve-given $lits $all)
   (if (== $lits ())
       $all
       (let $l (strip-not (car-atom $lits))
          (if (derived? $l)
              (solve-given (cdr-atom $lits) $all)
              (match &kb (obs $l 1) (solve-given (cdr-atom $lits) $all))))))
(= (derived-literals $lits)
   (if (== $lits ())
       ()
       (let $l (strip-not (car-atom $lits))
          (if (derived? $l)
              (cons-atom $l (derived-literals (cdr-atom $lits)))
              (derived-literals (cdr-atom $lits))))))
;; an Or antecedent's parents are those of each of its bodies (each a conjunction of literals)
(= (parents-of $a)
   (if (== (car-atom $a) Or)
       (parents-of-bodies (cdr-atom $a))
       (derived-literals (solve-given (literals $a) (literals $a)))))
(= (parents-of-bodies $bodies)
   (if (== $bodies ())
       ()
       (append (collapse-parents (car-atom $bodies)) (parents-of-bodies (cdr-atom $bodies)))))
;; a body whose given literals fail adds no parents
(= (collapse-parents $body)
   (case (collapse (parents-of $body)) ((() ()) (($ps) $ps))))

;; The part of the graph the queries are in: from each query of a live period, every node reached through parents
;; and children. A child is found by the index of antecedent literals: matching the node grounds the rule's
;; conclusion, or, for a rule across periods, the conclusion is tried at each live period; it is kept when the node
;; is among its parents. Nodes no query reaches are never built: a query's posterior depends only on its connected
;; part of the graph, and within the part barren nodes are dropped when it is solved.
(= (grow-graph! $queries)
   (let $_ (collapse (let* (($q (superpose $queries)) ($t (stmt-period $q)))
              (if (== (collapse (once (match &g (livep $t) True))) ())
                  (empty)
                  (if (derived? $q) (add-atom-nodup &g (todo $q)) (empty)))))
      (grow-loop)))
;; A worklist in the graph's space: take a node to do, build it, and add its parents and children not yet built.
;; Each step is sequenced by let*, so no match over the graph runs while the graph changes.
(= (node? $x) (if (== (collapse (once (match &g (node $x) True))) ()) False True))
(= (grow-loop)
   (case (collapse (once (match &g (todo $x) $x)))
      ((() done)
       (($x) (let* (($_ (remove-atom &g (todo $x)))
                    ($_ (if (node? $x) done (expand! $x))))
                (grow-loop))))))
(= (expand! $x)
   (let* (($_ (add-node! $x))
          ($parents (collapse (match &g (edge $par $x) $par)))
          ($children (children-of $x))
          ($_ (add-todos! $parents)))
      (add-todos! $children)))
(= (add-todos! $xs)
   (if (== $xs ())
       done
       (let* (($y (car-atom $xs))
              ($_ (if (node? $y) done (add-atom-nodup &g (todo $y)))))
          (add-todos! (cdr-atom $xs)))))
(= (children-of $x)
   (let* (($k (head-key $x))
          ($cs (collapse (match &kb (ant-ref $k $x $c) $c))))
      (collapse (let $c (superpose $cs)
         (if (is-ground $c)
             (if (is-parent? $x $c) $c (empty))
             (let* (($live (collapse (match &g (livep $t) $t)))
                    ($t (superpose $live))
                    ($ch (with-period $c $t)))
                (if (is-parent? $x $ch) $ch (empty))))))))
(= (is-parent? $x $ch)
   (let* (($rules (node-rules $ch))
          ($parents (collapse (let* ((($a2 $p2 $q2) (superpose $rules)) ($ps (parents-of $a2))) (superpose $ps)))))
      (is-member $x $parents)))
;; a live statement's node and the edges from its live parents
(= (add-node! $x)
   (let* (($_ (add-atom-nodup &g (node $x)))
          ($rules (node-rules $x)))
      (collapse (let ($a2 $p2 $q2) (superpose $rules)
         (let $ps (parents-of $a2) (collapse (let $par (superpose $ps)
            (let $pt (stmt-period $par)
               (if (== (collapse (once (match &g (livep $pt) True))) ())
                   (empty)
                   (add-atom-nodup &g (edge $par $x)))))))))))

(= (children $x) (collapse (match &g (edge $x $y) $y)))
(= (is-root? $x) (if (== (collapse (once (match &g (edge $p $x) $p))) ()) True False))

(= (subtree-size $x)
   (case (once (match &g (size $x $n) $n))
      (($n $n)
       (Empty (let $n (+ 1 (sum-sizes (children $x)))
                 (progn (add-atom &g (size $x $n)) $n))))))
(= (sum-sizes $xs)
   (if (== $xs ()) 0 (+ (subtree-size (car-atom $xs)) (sum-sizes (cdr-atom $xs)))))

;; children ordered by subtree size, smaller first (insertion sort; child lists are short)
(= (insert-by-size $x $sorted)
   (if (== $sorted ())
       ($x)
       (if (<= (subtree-size $x) (subtree-size (car-atom $sorted)))
           (cons-atom $x $sorted)
           (cons-atom (car-atom $sorted) (insert-by-size $x (cdr-atom $sorted))))))
(= (sort-by-size $xs)
   (if (== $xs ()) () (insert-by-size (car-atom $xs) (sort-by-size (cdr-atom $xs)))))

;; depth-first walk from $root: each node gets (visit $part $i $x); returns the next index
(= (walk $part $stack $i)
   (if (== $stack ())
       $i
       (let* (($x (car-atom $stack)) ($rest (cdr-atom $stack)))
          (case (collapse (once (match &g (visit $pp $j $x) $pp)))
             ((() (let $_ (add-atom &g (visit $part $i $x))
                     (walk $part (append (sort-by-size (children $x)) $rest) (+ $i 1))))
              (($pp) (let $_ (if (== $pp $part) done (add-atom-nodup &g (joined $part $pp)))
                        (walk $part $rest $i))))))))

(= (walk-all $roots $i)
   (if (== $roots ())
       done
       (let $r (car-atom $roots)
          (let $next (walk $r ($r) $i) (walk-all (cdr-atom $roots) $next)))))

(= (roots) (collapse (match &g (node $x) (if (is-root? $x) $x (empty)))))

;; ---------------- conditioning ----------------
(= (part-order $part) (collapse (match &g (visit $part $i $x) ($i $x))))
;; a match returns atoms in no particular order; msort orders (i x) pairs by i, in n log n
(= (by-index $pairs) (msort $pairs))
(= (seconds-of $pairs) (if (== $pairs ()) () (let ($i $x) (car-atom $pairs) (cons-atom $x (seconds-of (cdr-atom $pairs))))))

(= (evidence-goal $x)
   (case (collapse (once (match &kb (obs $x $v) $v)))
      ((() (empty)) ((1) $x) ((0) (naf $x)) ((1.0) $x) ((0.0) (naf $x)))))
(= (evidence-of $xs)
   (if (== $xs ()) () (let $rest (evidence-of (cdr-atom $xs))
       (case (collapse (evidence-goal (car-atom $xs))) ((() $rest) (($g) (cons-atom $g $rest)))))))

(= (prime $xs) (if (== $xs ()) done (let $_ (?prob-bdd (car-atom $xs)) (prime (cdr-atom $xs)))))

(= (part-of $q) (once (match &g (visit $part $i $q) $part)))

;; The relevant nodes of a part: the ancestors of its queries and of its observed nodes. Every other node is
;; barren (no query or evidence below it) and sums out, so it is neither primed nor conditioned on.
(= (mark-relevant! $x)
   (if (== (collapse (once (match &g (relevant $x) True))) ())
       (let $_ (add-atom &g (relevant $x)) (let $_ (collapse (match &g (edge $p $x) (mark-relevant! $p))) done))
       done))
(= (observed? $x) (if (== (collapse (once (match &kb (obs $x $v) $v))) ()) False True))
(= (relevant-order $part $queries)
   (let* (($_ (collapse (let $q (superpose $queries) (if (== (collapse (part-of $q)) ($part)) (mark-relevant! $q) (empty)))))
          ($_ (collapse (match &g (visit $part $i $x) (if (observed? $x) (mark-relevant! $x) (empty))))))
      (seconds-of (by-index (collapse (match &g (visit $part $i $x)
         (if (== (collapse (once (match &g (relevant $x) True))) ()) (empty) ($i $x))))))))

(= (answer-part $part $queries)
   (let* (($order (relevant-order $part $queries))
          ($_ (prime $order))
          ($e (?prob-bdd-ev (evidence-of $order)))
          ($le (wmc-log $e)))
      (collapse (let $q (superpose $queries)
         (if (== (part-of $q) $part)
             ($q (log-ratio (wmc-log (apply-bdd bdd-and (?prob-bdd $q) $e)) $le))
             (empty))))))

;; ---------------- trees: exact messages ----------------
;; A part is a tree when each of its nodes has one rule, with one body, whose derived literals are a single
;; positive literal: the node's parent (an edge of the graph), or, for the part's root, a resolved and labelled
;; statement. On a tree, normalized messages give the exact posterior in one pass up and one pass down, in time
;; linear in the part; every other part takes the BDD route.

;; the rule's key is bound first, so the lookup goes straight to the node's rules
(= (node-rules $x) (let $k (head-key $x) (collapse (match &kb (ctv $k $n $a $x $p $q) ($a $p $q)))))
(= (negated-literal? $lits)
   (if (== $lits ()) False (if (== (car-atom (car-atom $lits)) Not) True (negated-literal? (cdr-atom $lits)))))
;; (parent p q) of a tree node's rule; nothing when the rule is not of tree shape
(= (tree-rule $x)
   (case (node-rules $x)
      (((($a $p $q))
        (if (== (car-atom $a) Or) (empty)
            (if (negated-literal? (literals $a)) (empty)
                (case (collapse (parents-of $a)) (((($par)) ($par $p $q)) ($_ (empty)))))))
       ($_ (empty)))))
(= (label-of $s) (once (match &kb (lab $s $v) $v)))
(= (tree-node? $x)
   (case (collapse (tree-rule $x))
      (((($par $p $q)) (if (is-root? $x) (if (== (collapse (label-of $par)) ()) False True) True))
       ($_ False))))
(= (tree-part? $part)
   (== (collapse (match &g (visit $part $i $x) (if (tree-node? $x) (empty) $x))) ()))

;; Evidence impossible under the rates makes a mass of 0; the part is marked, and answers nothing.
(= (normalize2 $a $b)
   (let $s (+ $a $b)
      (if (> $s 0) ((/ $a $s) (/ $b $s)) (let $_ (add-atom-nodup &g impossible) (0.5 0.5)))))
(= (safe-div $a $b) (if (> $b 0) (/ $a $b) (let $_ (add-atom-nodup &g impossible) 0.0)))
;; (add-atom &kb ignore-evidence) makes the messages ignore observations: the posteriors become the priors
;; that the labels of resolved periods give (a diagnostic, for comparing with forward-only chaining).
(= (evidence-vec $x)
   (case (collapse (once (match &kb (obs $x $v) (if (== (collapse (match &kb ignore-evidence True)) ()) $v none))))
      ((() (1.0 1.0)) ((none) (1.0 1.0)) ((1) (0.0 1.0)) ((1.0) (0.0 1.0)) ((0) (1.0 0.0)) ((0.0) (1.0 0.0)))))

;; up: a node's likelihood of its subtree's evidence, (lam x l0 l1), and its message to its parent, (msg x m0 m1)
(= (upward $x)
   (let* ((($e0 $e1) (evidence-vec $x))
          (($l0 $l1) (times-messages (children $x) $e0 $e1))
          ($_ (add-atom &g (lam $x $l0 $l1))))
      ($l0 $l1)))
(= (times-messages $kids $a $b)
   (if (== $kids ())
       (normalize2 $a $b)
       (let* ((($m0 $m1) (child-message (car-atom $kids)))
              (($c $d) (normalize2 (* $a $m0) (* $b $m1))))
          (times-messages (cdr-atom $kids) $c $d))))
(= (child-message $c)
   (let* ((($l0 $l1) (upward $c))
          (($par $p $q) (tree-rule $c))
          ($m0 (+ (* (- 1 $q) $l0) (* $q $l1)))
          ($m1 (+ (* (- 1 $p) $l0) (* $p $l1)))
          ($_ (add-atom &g (msg $c $m0 $m1))))
      ($m0 $m1)))

;; down: a node's posterior P(x = 1), (post x a1), from its prior and its subtree's likelihood; a child's prior
;; is its rule applied to the parent's posterior without the child's own message
(= (downward $x $prior)
   (let* ((($l0 $l1) (once (match &g (lam $x $l0 $l1) ($l0 $l1))))
          (($a0 $a1) (normalize2 (* (- 1 $prior) $l0) (* $prior $l1)))
          ($_ (add-atom &g (post $x $a1))))
      (down-children (children $x) $a0 $a1)))
(= (down-children $kids $a0 $a1)
   (if (== $kids ())
       done
       (let* (($c (car-atom $kids))
              (($m0 $m1) (once (match &g (msg $c $m0 $m1) ($m0 $m1))))
              (($c0 $c1) (normalize2 (safe-div $a0 $m0) (safe-div $a1 $m1)))
              (($par $p $q) (tree-rule $c))
              ($_ (downward $c (+ (* $c0 $q) (* $c1 $p)))))
          (down-children (cdr-atom $kids) $a0 $a1))))
(= (root-prior $x)
   (let ($par $p $q) (tree-rule $x)
      (case (label-of $par) ((1 $p) (1.0 $p) (0 $q) (0.0 $q)))))

(= (tree-answers $part $queries)
   (let* (($_ (remove-atom &g impossible))
          ($_ (upward $part))
          ($_ (downward $part (root-prior $part))))
      (if (== (collapse (match &g impossible True)) ())
          (collapse (let $q (superpose $queries)
             (if (== (part-of $q) $part) ($q (once (match &g (post $q $a1) $a1))) (empty))))
          ())))

;; ---------------- the round ----------------
(= (ctv-reset!)
   (let* (($_ (clear-prob!))
          ($_ (remove-all &bdd)) ($_ (remove-all &bdd-table)) ($_ (remove-all &wmc-memo)) ($_ (remove-all &g)))
      done))

;; Each part is solved by messages when it is a tree, otherwise by the BDD route, whose program is installed
;; only when some part needs it.
(= (ctv-round $queries)
   (let* (($_ (ctv-reset!))
          ($_ (mark-live-periods!))
          ($_ (grow-graph! $queries))
          ($_ (walk-all (roots) 0))
          ($_ (merge-joined!))
          ($parts (queried-parts $queries))
          ($kinds (collapse (let $part (superpose $parts) (if (tree-part? $part) ($part tree) ($part bdd)))))
          ($_ (if (== (collapse (let ($part bdd) (superpose $kinds) $part)) ())
                  done
                  (let* (($_ (install-facts!)) ($_ (install-rules!))) done))))
      (collapse (let* ((($part $kind) (superpose $kinds))
                       ($qs (part-queries $part))
                       ($answers (if (== $kind tree) (tree-answers $part $qs) (answer-part $part $qs))))
            (superpose $answers)))))

;; The parts some query is in, each once, and each part's queries. A part no query reaches is not solved.
(= (queried-parts $queries)
   (let $_ (collapse (let* (($q (superpose $queries)) ($p (part-of $q)))
              (let $_ (add-atom-nodup &g (queried $p)) (add-atom &g (part-query $p $q)))))
      (collapse (match &g (queried $p) $p))))
(= (part-queries $part) (collapse (match &g (part-query $part $q) $q)))

;; Parts that share a node are one part. The walk records each pair that meets (joined a b); union-find over
;; those pairs gives each part its representative, a part root, and every visit moves to its representative's part.
;; Parts that never meet stay apart.
(= (uf-find $p) (case (once (match &g (uf $p $q) $q)) (($q (uf-find $q)) (Empty $p))))
(= (uf-union $a $b)
   (let* (($ra (uf-find $a)) ($rb (uf-find $b)))
      (if (== $ra $rb) done (add-atom &g (uf $rb $ra)))))
(= (merge-joined!)
   (let* (($_ (collapse (match &g (joined $a $b) (uf-union $a $b))))
          ($_ (collapse (match &g (uf $p $q) (let $r (uf-find $p) (add-atom-nodup &g (rep $p $r)))))))
      (collapse (match &g (rep $p $r)
         (collapse (match &g (visit $p $i $x)
            (let $_ (remove-atom &g (visit $p $i $x)) (add-atom &g (visit $r $i $x)))))))))

;; ---------------- diagnosis ----------------
;; After a round: the evidence goals that are impossible on their own (their BDD is false).
(= (ctv-impossible-evidence)
   (collapse (let* (($part (superpose (collapse (match &g (visit $p $i $p) $p))))
                    ($ev (evidence-of (seconds-of (by-index (part-order $part)))))
                    ($g (superpose $ev)))
                (if (== (?prob-bdd $g) bdd-0) $g (empty)))))
;; Why a goal has no proof: each body goal of each of its clauses, with what it proves to;
;; for a probabilistic switch, its template and stored fact.
(= (ctv-why $goal)
   (collapse (let* (($body (match &self (rule $goal $b) $b))
                    ($g (superpose $body)))
                ($g (collapse (prob-goal $g bdd-1))
                    (case $g (((aux $gid $i $h) (templates (collapse (match &prob-templates (prob-template $p $g) $p))
                                                   facts (collapse (match &prob-facts (prob-fact $id $q $g) ($id $q)))
                                                   raw (collapse (prob-goal-raw $g bdd-1))))
                              ($other -)))))))
