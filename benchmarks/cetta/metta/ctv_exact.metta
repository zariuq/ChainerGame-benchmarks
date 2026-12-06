;; Exact posteriors for a knowledge base of two-sided CTV implications over periods, all in MeTTa.
;;
;; Statements go in as the harness writes them:
;;   (: name (Implication A B) (CTV (STV p 1) (STV q 1)))   P(B | A) = p, P(B | not A) = q
;;   (: name S (STV v 1))                                   S observed (v 1) or not (v 0), or a label
;; A statement holds when one of its rules fires: a rule fires with p when its antecedent holds and with q when
;; it does not, each rule independently (a noisy-or of the rules). A period is live while it is unresolved; in
;; a period that is not live, a statement holds when it is labelled 1, and a statement no rule derives (such as
;; NextPeriod) holds when it is observed 1. Each round:
;;   1. the ground dependency graph is grown from the queries through parents and children (a
;;      statement no rule derives is a given link, solved against the observations);
;;   2. a depth-first walk from each root makes the parts; children with the smaller subtree come first;
;;      parts the walk finds sharing a node are merged, and only the parts a query is in are solved;
;;   3. a part that is a tree (one rule per node, one body, one positive derived literal) is solved
;;      exactly by normalized messages, one pass up and one down;
;;   4. any other part is solved exactly by bucket elimination over the part's bucket tree, one pass up and
;;      one down, in an order that takes first a variable of fewest neighbours; its cost grows as two to the
;;      number of variables its largest bucket holds. Only the ancestors of the part's queries and observed
;;      nodes enter: every other node is barren and sums out;
;;   5. a part whose relevant nodes derive one another in a cycle answers nothing: a table per node does not
;;      state the least model of rules that derive each other.

!(bind! &kb (new-space))
!(bind! &g (new-space))
!(bind! &ve (new-space))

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

;; ---------------- antecedents and live periods ----------------
;; add-atom stores its argument as written and superpose enumerates its argument as written, so every
;; computed value is bound by let first.
(= (antecedent-bodies $a) (if (== (car-atom $a) Or) (cdr-atom $a) ($a)))
(= (literals $a)
   (if (== (car-atom $a) And) (cdr-atom $a) ($a)))

;; the live periods: those with an observation and no resolution
(= (mark-live-periods!)
   (let $_ (collapse (match &kb (obs $s $v)
              (let $t (stmt-period $s)
                 (if (resolved? $t) (empty) (add-atom-nodup &g (livep $t))))))
      done))
;; empty a space
(= (clear-space! $space) (let $_ (collapse (match $space $x (remove-atom $space $x))) done))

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

;; the number of nodes below x, counting a node reached twice twice; on a cycle, a node met again below itself counts 0
(= (subtree-size $x)
   (case (once (match &g (size $x $n) $n))
      (($n $n)
       (Empty (if (== (collapse (once (match &g (sizing $x) True))) (True))
                  0
                  (let* (($_ (add-atom &g (sizing $x))) ($n (+ 1 (sum-sizes (children $x)))))
                     (progn (add-atom &g (size $x $n)) $n)))))))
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

;; ---------------- relevance ----------------
;; a match returns atoms in no particular order; msort orders (i x) pairs by i, in n log n
(= (by-index $pairs) (msort $pairs))
(= (seconds-of $pairs) (if (== $pairs ()) () (let ($i $x) (car-atom $pairs) (cons-atom $x (seconds-of (cdr-atom $pairs))))))

(= (part-of $q) (once (match &g (visit $part $i $q) $part)))

;; The relevant nodes of a part: the ancestors of its queries and of its observed nodes. Every other node is
;; barren (no query or evidence below it) and sums out, so it is left out.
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

;; ---------------- trees: exact messages ----------------
;; A part is a tree when each of its nodes has one rule, with one body, whose derived literals are a single
;; positive literal: the node's parent (an edge of the graph), or, for the part's root, a resolved and labelled
;; statement. On a tree, normalized messages give the exact posterior in one pass up and one pass down, in time
;; linear in the part; every other part takes elimination.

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

;; ---------------- other parts without a cycle: bucket elimination ----------------
;; The part's relevant nodes and their tables P(node | parents) factor the joint. Bucket elimination sums the product
;; one variable at a time (Dechter 1999); a second pass down the bucket tree it leaves gives every query's posterior
;; at the cost of about one more pass (Shenoy and Shafer 1990).
;;   - The variables are the relevant nodes that are not observed. An observed node is a value: conditioning on it
;;     restricts each table it is in.
;;   - The order takes next a variable with the fewest neighbours; of those, the one whose elimination joins the
;;     fewest pairs of its neighbours not yet joined; of those, the least in the standard order of terms. A
;;     variable's rank is its place in the order.
;;   - A table is a scope, the ranks of its variables in increasing order, and a tree: (t0 t1) holds the values
;;     at 0 and at 1 of the scope's first variable, and a leaf is a number.
;;   - A node's table is its rules' noisy-or: a rule fires with p when its antecedent holds and with q when it does
;;     not, and the node holds when some rule fires.
;;   - A table goes to the bucket of its first variable. Up: a bucket's tables are multiplied and its variable is
;;     summed out; the message goes to the bucket of its own first variable, the bucket's parent. Down: a bucket
;;     sends a child the product of its other tables and of its parent's message to it, summed onto the child's
;;     message's scope. Messages are normalized; one of sum 0 shows the evidence impossible.

;; (contract tables keep): the sum, over the variables of the tables that keep leaves out, of the tables' product,
;; as a tree over keep. Scopes and keep are increasing; a variable of keep that no table has repeats the tree below.
(= (contract $tables $keep)
   (let $v (first-variable $tables none)
      (if (== $keep ())
          (if (== $v none)
              (leaf-product $tables 1.0)
              (+ (contract (at-value $tables $v 0) ()) (contract (at-value $tables $v 1) ())))
          (let $k (car-atom $keep)
             (if (== $v none)
                 (let $r (contract $tables (cdr-atom $keep)) ($r $r))
                 (if (< $k $v)
                     (let $r (contract $tables (cdr-atom $keep)) ($r $r))
                     (if (== $k $v)
                         (let $rest (cdr-atom $keep)
                            ((contract (at-value $tables $v 0) $rest) (contract (at-value $tables $v 1) $rest)))
                         (tree-add (size-atom $keep) (contract (at-value $tables $v 0) $keep)
                                   (contract (at-value $tables $v 1) $keep)))))))))
(= (first-variable $tables $least)
   (if (== $tables ())
       $least
       (let* ((($s $t) (car-atom $tables)) ($rest (cdr-atom $tables)))
          (if (== $s ())
              (first-variable $rest $least)
              (let $v (car-atom $s)
                 (if (== $least none)
                     (first-variable $rest $v)
                     (first-variable $rest (if (< $v $least) $v $least))))))))
;; the tables at value b of v, where v is the first variable of each table it is in
(= (at-value $tables $v $b)
   (if (== $tables ())
       ()
       (let* ((($s $t) (car-atom $tables)) ($rest (at-value (cdr-atom $tables) $v $b)))
          (if (== $s ())
              (cons-atom ($s $t) $rest)
              (if (== (car-atom $s) $v)
                  (let ($t0 $t1) $t (cons-atom ((cdr-atom $s) (if (== $b 0) $t0 $t1)) $rest))
                  (cons-atom ($s $t) $rest))))))
(= (leaf-product $tables $acc)
   (if (== $tables ()) $acc (let ($s $t) (car-atom $tables) (leaf-product (cdr-atom $tables) (* $acc $t)))))
(= (tree-add $d $x $y)
   (if (== $d 0)
       (+ $x $y)
       (let* ((($x0 $x1) $x) (($y0 $y1) $y) ($e (- $d 1))) ((tree-add $e $x0 $y0) (tree-add $e $x1 $y1)))))
(= (tree-sum $d $x)
   (if (== $d 0) $x (let* ((($x0 $x1) $x) ($e (- $d 1))) (+ (tree-sum $e $x0) (tree-sum $e $x1)))))
(= (tree-scale $d $x $c)
   (if (== $d 0) (* $x $c) (let* ((($x0 $x1) $x) ($e (- $d 1))) ((tree-scale $e $x0 $c) (tree-scale $e $x1 $c)))))
;; (sum tree/sum) of a tree of depth d; a tree of sum 0 stays as it is
(= (normalized $d $x)
   (let $z (tree-sum $d $x) (if (> $z 0) ($z (tree-scale $d $x (/ 1.0 $z))) (0 $x))))
;; A product of many numbers in one leaf can fall below the least double, so the tables are multiplied at most 16 at
;; a time: beyond 16, the first 16 are multiplied onto their own scope and normalized first.
(= (batched $tables)
   (if (<= (size-atom $tables) 16)
       $tables
       (let* ((($head $rest) (split-at 16 $tables))
              ($s (scope-union $head))
              (($z $t) (normalized (size-atom $s) (contract $head $s))))
          (batched (cons-atom ($s $t) $rest)))))
(= (split-at $n $xs)
   (if (== $n 0)
       (() $xs)
       (if (== $xs ()) (() ()) (let ($a $b) (split-at (- $n 1) (cdr-atom $xs)) ((cons-atom (car-atom $xs) $a) $b)))))

;; ---- the order ----
;; (nb a b) both ways for variables in a table together; (deg a n) and (at-degree n a) index the degrees
(= (adjacent? $a $b) (== (collapse (once (match &ve (nb $a $b) True))) (True)))
(= (link! $a $b)
   (if (== $a $b) done (if (adjacent? $a $b) done (let $_ (add-atom &ve (nb $a $b)) (add-atom &ve (nb $b $a))))))
(= (link-pairs! $xs)
   (if (== $xs ()) done (let* (($a (car-atom $xs)) ($rest (cdr-atom $xs)) ($_ (link-each! $a $rest))) (link-pairs! $rest))))
(= (link-each! $a $ys) (if (== $ys ()) done (let $_ (link! $a (car-atom $ys)) (link-each! $a (cdr-atom $ys)))))
(= (unlink! $x $ns)
   (if (== $ns ())
       done
       (let* (($a (car-atom $ns)) ($_ (remove-atom &ve (nb $a $x))) ($_ (remove-atom &ve (nb $x $a)))) (unlink! $x (cdr-atom $ns)))))
(= (neighbours $a) (collapse (match &ve (nb $a $b) $b)))
(= (forget-degree! $a)
   (let $ds (collapse (match &ve (deg $a $d) $d))
      (if (== $ds ()) done (let $d (car-atom $ds) (let $_ (remove-atom &ve (deg $a $d)) (remove-atom &ve (at-degree $d $a)))))))
(= (set-degree! $a)
   (let* (($_ (forget-degree! $a)) ($n (size-atom (neighbours $a))) ($_ (add-atom &ve (deg $a $n))))
      (add-atom &ve (at-degree $n $a))))
(= (set-degrees! $xs) (if (== $xs ()) done (let $_ (set-degree! (car-atom $xs)) (set-degrees! (cdr-atom $xs)))))
;; the variables of fewest neighbours (some variable is left)
(= (fewest-neighbours $d)
   (let $c (collapse (match &ve (at-degree $d $a) $a)) (if (== $c ()) (fewest-neighbours (+ $d 1)) $c)))
;; the pairs of a's neighbours not yet joined
(= (fill $a) (missing-pairs (neighbours $a) 0))
(= (missing-pairs $xs $acc)
   (if (== $xs ()) $acc (let* (($b (car-atom $xs)) ($rest (cdr-atom $xs))) (missing-pairs $rest (missing-from $b $rest $acc)))))
(= (missing-from $b $ys $acc)
   (if (== $ys ()) $acc (missing-from $b (cdr-atom $ys) (if (adjacent? $b (car-atom $ys)) $acc (+ $acc 1)))))
(= (least-fill $cands $best $bf)
   (if (== $cands ())
       $best
       (let* (($c (car-atom $cands)) ($rest (cdr-atom $cands)) ($f (fill $c)))
          (if (< $f $bf)
              (least-fill $rest $c $f)
              (if (== $f $bf) (if (@< $c $best) (least-fill $rest $c $f) (least-fill $rest $best $bf)) (least-fill $rest $best $bf))))))
(= (eliminate-vertex! $x)
   (let* (($ns (neighbours $x)) ($_ (link-pairs! $ns)) ($_ (unlink! $x $ns)) ($_ (forget-degree! $x)))
      (set-degrees! $ns)))
(= (order! $i $n)
   (if (== $i $n)
       done
       (let* (($cands (fewest-neighbours 0))
              ($c0 (car-atom $cands))
              ($x (if (== (cdr-atom $cands) ()) $c0 (least-fill (cdr-atom $cands) $c0 (fill $c0))))
              ($_ (add-atom &ve (rank $x $i)))
              ($_ (eliminate-vertex! $x)))
          (order! (+ $i 1) $n))))

;; ---- the tables ----
(= (family $x) (cons-atom $x (collapse (match &g (edge $p $x) $p))))
(= (observed-value $x) (case (collapse (once (match &ve (ev $x $v) $v))) ((() none) (($v) $v))))
(= (ignoring-evidence?) (== (collapse (once (match &kb ignore-evidence True))) (True)))
(= (mark-evidence! $xs)
   (if (ignoring-evidence?)
       done
       (let $_ (collapse (let $x (superpose $xs)
                  (case (collapse (once (match &kb (obs $x $v) $v)))
                     ((() (empty)) (($v) (let $b (if (> $v 0.5) 1 0) (add-atom &ve (ev $x $b))))))))
          done)))
(= (unobserved $xs)
   (if (== $xs ()) () (let* (($x (car-atom $xs)) ($rest (unobserved (cdr-atom $xs)))) (if (== (observed-value $x) none) (cons-atom $x $rest) $rest))))
(= (link-families! $xs)
   (if (== $xs ()) done (let $_ (link-pairs! (unobserved (family (car-atom $xs)))) (link-families! (cdr-atom $xs)))))

;; A node's rules as (bodies p q). A body is the list of (node value) it needs: its given literals are solved against
;; the observations (one body per solution), and a literal of a statement that is not a node is read as a fact.
(= (node-table-rules $x)
   (let $rules (node-rules $x)
      (collapse (let* ((($a $p $q) (superpose $rules)) ($bodies (antecedent-bodies $a)))
                   ((collapse (let* (($body (superpose $bodies)) ($g (ground-literals (literals $body))) ($c (compiled-body $g)))
                                 (if (== $c dropped) (empty) $c)))
                    $p $q)))))
(= (ground-literals $lits)
   (if (== $lits ())
       ()
       (let* (($l (car-atom $lits)) ($rest (cdr-atom $lits)))
          (if (== (car-atom $l) Not)
              (let $g (ground-literals $rest) (cons-atom $l $g))
              (if (derived? $l)
                  (let $g (ground-literals $rest) (cons-atom $l $g))
                  (match &kb (obs $l 1) (ground-literals $rest)))))))
;; what the body needs, or dropped when a fact makes it false
(= (compiled-body $lits)
   (if (== $lits ())
       ()
       (let* (($term (literal-term (car-atom $lits))) ($rest (compiled-body (cdr-atom $lits))))
          (if (== $rest dropped) dropped (if (== $term False) dropped (if (== $term True) $rest (cons-atom $term $rest)))))))
(= (literal-term $l)
   (if (== (car-atom $l) Not)
       (let $s (car-atom (cdr-atom $l)) (if (node? $s) ($s 0) (not (fact? $s))))
       (if (node? $l) ($l 1) (fact? $l))))
;; a statement that is not a node: labelled 1, or, when no rule derives it, observed 1
(= (fact? $s)
   (if (== (collapse (once (match &kb (lab $s 1) True))) (True))
       True
       (if (derived? $s) False (== (collapse (once (match &kb (obs $s 1) True))) (True)))))

(= (env-value $x $env)
   (if (== $env ()) none (let ($y $v) (car-atom $env) (if (== $y $x) $v (env-value $x (cdr-atom $env))))))
(= (body-holds? $body $env)
   (if (== $body ()) True (let ($s $want) (car-atom $body) (if (== (env-value $s $env) $want) (body-holds? (cdr-atom $body) $env) False))))
(= (some-body-holds? $bodies $env)
   (if (== $bodies ()) False (if (body-holds? (car-atom $bodies) $env) True (some-body-holds? (cdr-atom $bodies) $env))))
(= (none-fires $rules $env $acc)
   (if (== $rules ())
       $acc
       (let* ((($bodies $p $q) (car-atom $rules)) ($rate (if (some-body-holds? $bodies $env) $p $q)))
          (none-fires (cdr-atom $rules) $env (* $acc (- 1 $rate))))))
(= (table-leaf $x $rules $env)
   (let $none (none-fires $rules $env 1.0) (if (== (env-value $x $env) 1) (- 1.0 $none) $none)))
(= (table-tree $x $rules $ranked $env)
   (if (== $ranked ())
       (table-leaf $x $rules $env)
       (let* ((($r $y) (car-atom $ranked)) ($rest (cdr-atom $ranked)))
          ((table-tree $x $rules $rest (cons-atom ($y 0) $env)) (table-tree $x $rules $rest (cons-atom ($y 1) $env))))))
(= (firsts $pairs) (if (== $pairs ()) () (let ($r $y) (car-atom $pairs) (cons-atom $r (firsts (cdr-atom $pairs))))))
(= (rank-of $x) (once (match &ve (rank $x $r) $r)))
;; a node's table, into the bucket of its first variable; a table with no variable is a number, and 0 shows the
;; evidence impossible
(= (node-table! $x)
   (let* (($fam (family $x))
          ($ranked (msort (collapse (let* (($y (superpose $fam)) ($r (rank-of $y))) ($r $y)))))
          ($env (collapse (let* (($y (superpose $fam)) ($v (once (match &ve (ev $y $v) $v)))) ($y $v))))
          ($t (table-tree $x (node-table-rules $x) $ranked $env))
          ($scope (firsts $ranked)))
      (if (== $scope ())
          (if (> $t 0) done (add-atom-nodup &g impossible))
          (let $i (car-atom $scope) (add-atom &ve (holds $i $scope $t table))))))
(= (node-tables! $xs) (if (== $xs ()) done (let $_ (node-table! (car-atom $xs)) (node-tables! (cdr-atom $xs)))))

;; ---- the passes ----
(= (merge-scopes $a $b)
   (if (== $a ())
       $b
       (if (== $b ())
           $a
           (let* (($x (car-atom $a)) ($y (car-atom $b)))
              (if (== $x $y)
                  (cons-atom $x (merge-scopes (cdr-atom $a) (cdr-atom $b)))
                  (if (< $x $y) (cons-atom $x (merge-scopes (cdr-atom $a) $b)) (cons-atom $y (merge-scopes $a (cdr-atom $b)))))))))
(= (scope-union $tables)
   (if (== $tables ()) () (let ($s $t) (car-atom $tables) (merge-scopes $s (scope-union (cdr-atom $tables))))))
(= (up! $i $n)
   (if (== $i $n)
       done
       (let* (($tables (collapse (match &ve (holds $i $s $t $o) ($s $t))))
              ($keep (cdr-atom (scope-union $tables)))
              (($z $m) (normalized (size-atom $keep) (contract (batched $tables) $keep)))
              ($_ (if (> $z 0) done (add-atom-nodup &g impossible)))
              ($_ (if (== $keep ())
                      done
                      (let $j (car-atom $keep) (let $_ (add-atom &ve (holds $j $keep $m (up $i))) (add-atom &ve (parent $i $j)))))))
          (up! (+ $i 1) $n))))
;; a bucket's tables and its parent's message to it, all but omit
(= (bucket-tables $p $omit)
   (let* (($own (collapse (match &ve (holds $p $s $t $o) (if (== $o $omit) (empty) ($s $t)))))
          ($above (collapse (match &ve (down $p $s $t) ($s $t)))))
      (append $own $above)))
;; the buckets whose subtrees hold a query
(= (want! $i)
   (if (== (collapse (once (match &ve (wanted $i) True))) (True))
       done
       (let $_ (add-atom &ve (wanted $i)) (case (collapse (match &ve (parent $i $j) $j)) ((() done) (($j) (want! $j)))))))
(= (send-down! $j)
   (case (collapse (match &ve (parent $j $p) $p))
      ((() done)
       (($p) (let* (($sep (once (match &ve (holds $p $s $t (up $j)) $s)))
                    (($z $m) (normalized (size-atom $sep) (contract (batched (bucket-tables $p (up $j))) $sep))))
                 (add-atom &ve (down $j $sep $m)))))))
(= (down! $j)
   (if (< $j 0)
       done
       (let $_ (if (== (collapse (once (match &ve (wanted $j) True))) (True)) (send-down! $j) done) (down! (- $j 1)))))
(= (query-posterior $q)
   (case (observed-value $q)
      ((none (let* (($r (rank-of $q)) (($m0 $m1) (contract (batched (bucket-tables $r none)) ($r))) ($z (+ $m0 $m1)))
                (if (> $z 0) (/ $m1 $z) (let $_ (add-atom-nodup &g impossible) 0.0))))
       ($v (+ 0.0 $v)))))

;; Whether the nodes, each with every parent among them, have no cycle: Kahn's count of the nodes that can be
;; taken parents first.
(= (acyclic? $nodes)
   (let* (($_ (clear-space! &ve))
          ($_ (collapse (let* (($x (superpose $nodes)) ($d (size-atom (collapse (match &g (edge $p $x) $p))))) (add-atom &ve (waiting $x $d)))))
          ($taken (kahn (collapse (match &ve (waiting $x 0) $x)) 0))
          ($_ (clear-space! &ve)))
      (== $taken (size-atom $nodes))))
(= (kahn $ready $taken)
   (if (== $ready ())
       $taken
       (let* (($x (car-atom $ready)) ($kids (children $x)) ($more (release $kids ())))
          (kahn (append (cdr-atom $ready) $more) (+ $taken 1)))))
(= (release $kids $acc)
   (if (== $kids ())
       $acc
       (let $y (car-atom $kids)
          (case (collapse (once (match &ve (waiting $y $d) $d)))
             ((() (release (cdr-atom $kids) $acc))
              (($d) (let* (($_ (remove-atom &ve (waiting $y $d))) ($e (- $d 1)) ($_ (add-atom &ve (waiting $y $e))))
                       (release (cdr-atom $kids) (if (== $e 0) (cons-atom $y $acc) $acc)))))))))

(= (elimination-answers $part $queries $nodes)
   (let* (($_ (remove-atom &g impossible))
          ($_ (clear-space! &ve))
          ($_ (mark-evidence! $nodes))
          ($vars (unobserved $nodes))
          ($_ (link-families! $nodes))
          ($_ (set-degrees! $vars))
          ($n (size-atom $vars))
          ($_ (order! 0 $n))
          ($_ (node-tables! $nodes))
          ($_ (up! 0 $n))
          ($_ (collapse (let $q (superpose $queries) (case (observed-value $q) ((none (want! (rank-of $q))) ($v done))))))
          ($_ (down! (- $n 1)))
          ($answers (collapse (let $q (superpose $queries) ($q (query-posterior $q))))))
      (if (== (collapse (match &g impossible True)) ()) $answers ())))

;; A part that is not a tree: elimination when its relevant nodes have no cycle. A part with a cycle answers nothing
;; and is marked (cyclic part): a table per node does not state the least model of rules that derive each other.
(= (loop-answers $part $queries)
   (let $nodes (relevant-order $part $queries)
      (if (acyclic? $nodes)
          (elimination-answers $part $queries $nodes)
          (let $_ (add-atom &g (cyclic $part)) ()))))

;; ---------------- the round ----------------
(= (ctv-reset!)
   (let* (($_ (clear-space! &g)) ($_ (clear-space! &ve))) done))

;; Each part is solved by messages when it is a tree, otherwise by elimination (loop-answers).
(= (ctv-round $queries)
   (let* (($_ (ctv-reset!))
          ($_ (mark-live-periods!))
          ($_ (grow-graph! $queries))
          ($_ (walk-all (roots) 0))
          ($_ (merge-joined!))
          ($parts (queried-parts $queries))
          ($kinds (collapse (let $part (superpose $parts) (if (tree-part? $part) ($part tree) ($part loop))))))
      (collapse (let* ((($part $kind) (superpose $kinds))
                       ($qs (part-queries $part))
                       ($answers (if (== $kind tree) (tree-answers $part $qs) (loop-answers $part $qs))))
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
