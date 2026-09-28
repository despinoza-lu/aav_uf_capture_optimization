
from orbit.interfaces import System
from orbit.unit_library import *

inlValveA   = InletValveA(name='inlValveA')
inlValveB   = InletValveB(name='inlValveB')

pump        = PumpPure(name='pump')

injValve    = InjectionValvePure(name='injValve', maps={'manual_Load':2, 'sys_waste':5, 'samp_waste':4, 'inject':1, 'direct inject': 0}) # V9H-Inj


versValve1  = VersatileValve(name='versValve1', number=1, maps = {'ToLoop':2,
                                                                 'ToCol':0}) # V9H-V

loopValve   = LoopValve(name='loopValve', maps = {'Polish': 2, 'Capture':1,'bypass':0}) # V9H-Occ

colValve    = ColumnValvePure(name='colValve', maps={'bypass':0, 'column1':1, 'UF':2}) 



versValve2  = VersatileValve(name='versValve2', number=2, maps= {'LooptoOutlet':0, 'ColumnToOutlet':2}) # V9H-V


uvSens      = UvSensorMultiPure(name='uvSens') # V9-M
condSens    = ConductivitySensor(name='condSens')
pHsensor      = PhSensor(name='pHsensor') # V9H-pH # volume flow cell 76e-3 ml not included


outlValve   = OutletValve10portsPure(name='outlValve', 
                                   maps={'recirculate':1, 'waste': 11, 're-UF': 10, 'out2': 2, 'out3': 3, 'out4':4, 'ToFractionator': 0}) #out 2 = Capture FT, out3 = AEX FT, out4 = AEX Elu, out10 = Fractionator 

advanced 	 = Advanced(name='advanced')
pressures    = Pressures(name='pressures')


alarm = AlarmPure(name = 'Alarm')

samplePump  = SamplePumpPure(name='samplePump')
sampleValve = SampleValvePure(name='sampleValve', maps = {'Bypass':0, 'Sample':1})


pressuresExt =PressuresExt(name = 'pressuresExt', address='COM11') 

balance1 = BalanceKern(name = 'balance1', address='COM12')

balance2 = BalanceKern(name = 'balance2', address='COM9')

frac = FracF9C(name= 'frac')


class SystemPure(System):

    def __init__(self,**args):
        
        self.inlValveA   = inlValveA
        self.inlValveB   = inlValveB
        self.pump        = pump
        self.injValve    = injValve
        self.versValve1  = versValve1
        self.colValve    = colValve
        self.loopValve   = loopValve
        self.versValve2  = versValve2
        self.uvSens      = uvSens
        self.condSens    = condSens
        self.pHsensor      = pHsensor
        self.outlValve   = outlValve
        self.advanced 	  = advanced
        self.alarm       = alarm        
        self.pressures   = pressures
        self.samplePump  = samplePump
        self.sampleValve = sampleValve
        self.balance1     = balance1
        self.balance2    = balance2
        self.frac = frac
        self.pressuresExt = pressuresExt
        
        System.__init__(self,**args)

    def set_flowpath(self,ICSstep):
        S=self
        if ICSstep == 1:   #UF
            
            posinj = 'direct inject'
            posv1 = 'ToCol'
            posv2 = 'ColumnToOutlet'
            posloop = 'bypass'
            posout = 're-UF' 
            poscol = 'UF'
            possamp = 'Sample'
        
        elif ICSstep == 2:   #Capture Equi
        
            posinj = 'manual_Load'        
            posv1 = 'ToLoop'
            posv2 = 'LooptoOutlet'
            posloop = 'Capture'                                    
            posout = 'waste'  
            poscol = 'bypass'
            possamp = 'Sample'
        
        
        elif ICSstep == 3:   #Capture Load
        
            posinj = 'direct inject'        
            posv1 = 'ToLoop'
            posv2 = 'LooptoOutlet'
            posloop = 'Capture'                                    
            posout = 'out2'  
            poscol = 'bypass'
            possamp = 'Sample'
            
            
        elif ICSstep == 4:    #Wash and Elute Capture 
            
            posinj = 'manual_Load'
            posv1 = 'ToLoop'
            posv2 = 'LooptoOutlet'
            posloop = 'Capture'
            posout = 'out2' 
            poscol = 'column1'
            possamp = 'Sample'
            
        
      
            
            
        else:
            raise Exception("wrong input to ICSstep")
            

        S.injValve.set(position=S.injValve.maps[posinj])
        S.versValve1.set(position=S.versValve1.maps[posv1])
        S.versValve2.set(position=S.versValve2.maps[posv2])
        S.loopValve.set(position= S.loopValve.maps[posloop])
        S.outlValve.set(position=S.outlValve.maps[posout]) 
        S.sampleValve.set(position=S.sampleValve.maps[possamp])
        S.colValve.set(position=S.colValve.maps[poscol])
        S.pHsensor.pH_ON(pH_pos=1, restrictor_pos=1)
        

if __name__ == '__main__':
    S = SystemPure(mode = 'test', connection = 'api')
