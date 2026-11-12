"""Native stated likelihood-rule counting, class -> feature.
No source reliabilities or hidden generator parameters are supplied.
"""
import time
from supplynet.core_backend import CoreBackend,NAME,parse
from . import metta
class ConflictCoreBackend(CoreBackend):
    name=NAME
    def __init__(self):super().__init__(node_predicates=False)
    def begin(self,world,history):
        self.ingest(metta.system_rules(world))
        self.ingest(metta.likelihood_rules(world))
        for day in history:
            self.ingest(metta.claims(day.reports,day.name));self.resolve(day)
        self.rates()
    def beliefs(self,day,keys,budget):
        start=time.perf_counter();self.ingest(metta.claims(day.reports,day.name))
        return self.core.ask_many([(key,['Up',*key]) for key in keys],day.name,started=start)
    def resolve(self,day):self.ingest(metta.labels(day))
    def stats(self):return self.summary()
