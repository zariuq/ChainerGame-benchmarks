"""Audited translations of the declarative NAL files with expressible inputs.
All truth values and named rules come from the NAL file. The core's native
conditional questions express class questions; no conditional rate is fitted
outside the engine. Default NAL judgement truth is (1,.9).
"""
from supplynet.core_backend import sexp

def tell(name,stmt,s=1,c=.9):return '!'+sexp(['tell',name,stmt,['STV',s,c]])
def rule(name,p,q,s=1,c=.9):return tell(name,['=>',p,q],s,c)
def fact(name,p,*args,s=1,c=.9):return tell(name,[p,*args],s,c)
def ask(stmt):return '!'+sexp(['ask',stmt])

def cases():
 d={}
 # Only the declarative question precedes the goal/operation test.
 d['circus']=[rule('tent',['Close','circus','$t'],['Seen','tent','$t']),rule('lion',['Close','circus','$t'],['Seen','lion','$t']),rule('left',['And',['Close','circus','$t'],['Act','left','$t']],['Close','cinema',['Next','$t']]),fact('seen','Seen','tent','now'),ask(['Close','circus','now'])]
 d['penguin']=[fact('p','Penguin','pingu'),fact('s','Raven','sam'),rule('exception',['Penguin','$x'],['Not',['Fly','$x']]),rule('rb',['Raven','$x'],['Bird','$x']),rule('pb',['Penguin','$x'],['Bird','$x']),rule('bf',['Bird','$x'],['Fly','$x']),ask(['Fly','sam']),ask(['Fly','pingu'])]
 d['asthma2']=[rule('stress',['Stressed','$x'],['Smokes','$x'],c=.99),rule('friend',['And',['Smokes','$y'],['Friend','$y','$x']],['Smokes','$x']),rule('asthma',['Smokes','$x'],['Asthma','$x']),fact('smokes','Smokes','angelika'),fact('f1','Friend','angelika','jonas'),fact('f2','Friend','jonas','angelika'),ask(['Asthma','jonas']),ask(['Asthma','angelika']),fact('stressj','Stressed','jonas'),ask(['Asthma','jonas']),ask(['Asthma','angelika'])]
 d['smokes']=[rule('cancer',['Smokes','$x'],['Cancerous','$x'],s=.6),rule('f1',['And',['Smokes','$y'],['Friend','$x','$y']],['Smokes','$x']),rule('f2',['And',['Smokes','$y'],['Friend','$y','$x']],['Smokes','$x'])]+[fact('friend'+str(i),'Friend',a,b,s=s) for i,(a,b,s) in enumerate([('Anna','Bob',1),('Anna','Edward',1),('Anna','Frank',1),('Edward','Frank',1),('Gary','Helen',1),('Gary','Frank',0)])]+[fact('a','Smokes','Anna'),fact('e','Smokes','Edward')]+[ask(['Cancerous',x]) for x in ['Edward','Anna','Bob','Frank','Gary','Helen','$who']]
 d['relationalnetwork']=[rule('symS',['Same','$x','$y'],['Same','$y','$x']),rule('transS',['And',['Same','$x','$z'],['Same','$z','$y']],['Same','$x','$y']),rule('symO',['Opposite','$x','$y'],['Opposite','$y','$x']),rule('oo',['And',['Opposite','$x','$z'],['Opposite','$z','$y']],['Same','$x','$y']),rule('so',['And',['Same','$x','$z'],['Opposite','$z','$y']],['Opposite','$x','$y']),rule('os',['And',['Opposite','$x','$z'],['Same','$z','$y']],['Opposite','$x','$y'])]+[fact('f'+str(i),pred,'A1',obj) for i,(pred,obj) in enumerate([('Same','B1'),('Same','C1'),('Opposite','B2'),('Opposite','C2')])]+[ask([pred,a,b]) for pred,a,b in [('Same','C1','B1'),('Same','B2','C2'),('Opposite','B1','C2'),('Opposite','C1','B2')]]
 # These two expected questions precede the procedural part. Numbers are symbols.
 d['numbers']=[rule('trans',['And',['Smaller','$x','$z'],['Smaller','$z','$y']],['Smaller','$x','$y'])]+[fact('n'+str(i),'Smaller',i,i+1) for i in [1,2,3]]+[ask(['Smaller',1,3]),ask(['Smaller',2,4])]
 d['greenplant']=[fact('p1','Plant','inst1'),fact('g1','Green','inst1',s=.7),fact('p2','Plant','inst2'),fact('g2','Green','inst2',s=.8),ask(['=>',['Plant','$x'],['Green','$x']])]
 d['threelegdog']=[fact('f','Dog','fido'),fact('s','Dog','snoopy'),rule('da',['Dog','$x'],['Animal','$x']),rule('d4',['Dog','$x'],['HasLeg','$x',4]),fact('f3','HasLeg','fido',3),rule('c2',['Chicken','$x'],['HasLeg','$x',2]),rule('ca',['Chicken','$x'],['Animal','$x']),ask(['HasLeg','fido','$n']),ask(['HasLeg','snoopy','$n']),ask(['=>',['Dog','$x'],['HasLeg','$x',4]]),ask(['=>',['Animal','$x'],['HasLeg','$x',2]]),ask(['=>',['Animal','$x'],['HasLeg','$x',4]])]
 return d
