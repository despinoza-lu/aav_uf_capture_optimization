# -*- coding: utf-8 -*-
"""
Created between 2024-2026

@author: julius

"""

import numpy as np
import pandas as pd
from orbit.unit_library_misc import Tube, Flask
from orbit.common_functions import printc

from projects.AAV_UF_Capture_Optimization.Orbit.system import *
from projects.AAV_UF_Capture_Optimization.Orbit.process import Phase, Process, Sync, ExternalSync



def startClient(S, runMode):



    #%% Inlet valve positions
    pos={'equiCap':        {'A':1},	
    	 'washCap':        {'A':1},
         'eluCap':         {'A':2},
         'wash2Cap':       {'A':3},	
         'equiPol':        {'A':4},
         'washPol':        {'A':4},
         'pumpA_etoh':     {'A':6},
         'pumpA_h2o':      {'A':7},
         'eluPol' :        {'B':1},
         'cip1Cap':        {'B':2},
         'cip2Cap':        {'B':3},        
         'cipPol':         {'B':4},
         'pumpB_h2o':      {'B':5},
         'pumpB_etoh':     {'B':6},
         'wash_load':      {'S':0}}           

    

    
    #%% Column and system parameters  
    
    # Capture column
    V_C = 1.0

    # Phase length Capture
    # Qload_C = 1.
    Qequi_C = 5.#CV
    Qwash_C = 5.
    Qwash_load_C = 3. #3 mL
    
    Qelu_C = 5.
    
    Qreg_C = 5.
    Qcip_C = 5.
    

    
    
    flow_speed_ratio = 1.0 #################
    
    F_max = 25.0 
    
    F_UF = 15.0 
    
    # Flow rate and time - Capture 
    
    Fload_C = 0.33*V_C*flow_speed_ratio
    Fequi_C = V_C*flow_speed_ratio
    Fwash_C = V_C*flow_speed_ratio   
    Felu_C = V_C*flow_speed_ratio    
    Freg_C = V_C*flow_speed_ratio   
    Fcip_C = V_C*flow_speed_ratio
    
    

    tequi_C = Qequi_C*V_C/Fequi_C*60.
    twash_C = Qwash_C*V_C/Fwash_C*60.
    twash_load_C = Qwash_load_C*V_C/Fload_C*60.
    
    telu_C = Qelu_C*V_C/Felu_C*60.
    
    
    treg_C = Qreg_C*V_C/Freg_C*60.
    tcip_C = Qcip_C*V_C/Fcip_C*60.
    tcip2_C = Qcip_C*V_C/Fload_C*60.*0.4
    

    #Deadvolumes
    V_dead_UV_to_Outlet = 0.48 # mL
    V_dead_Cond_to_Out = 0.406 # mL
    V_Cap_Elu = 10. # mL, After 10 CV - timeout 
    V_delayToFrac = 0.948 #mL 
    V_delayToOut  = 0.526 #mL, DelayToFrac - tubing between outlet valve and Frac
    
    # dead times
    t_delay_UV_to_Out = V_dead_UV_to_Outlet / Fwash_C * 60. 
    t_delay_Cond_to_Out = V_dead_Cond_to_Out/Fwash_C * 60.
    t_timeout_Cap_elu = V_Cap_Elu/Felu_C * 60.
    
    

    #%% Settings

    Settings_phase = Phase(name='Settings',
                     Settings = True)

    
    #%% ICS position phases
    
    #ICS UF
    Step1 =  Phase(name = 'Step1',
                    ICSpos = 1) 
    
    #ICS Capture Equi
    Step2 = Phase(name = 'Step2',
                   ICSpos = 2)  
    
    #ICS Capture Load
    Step3 =  Phase(name = 'Step3',
                    ICSpos = 3) 
    
    #ICS Elute Capture and Transfer to Desalt
    Step4 = Phase(name = 'Step4',
                   ICSpos = 4)  
    
    
    AutozeroUV = Phase(name= 'AutozeroUV',
                     Autozero = True)

    #%% Fractionation
        
    
    frac_options = {'delayVolumeFrac': V_delayToFrac,
                    'delayVolumeOutlet': V_delayToOut,
                    'size': 0.5, 
                    'base': 'Volume', 
                    'tubeType': 'All tube types'} 
    
    #%% UFDF
    
    UF = Phase(name = 'UF',
               PressureControl = True, 
               UF_Stop = True)
               # FlowRate = F_UF)
    
    Flush_UF = Phase(name = 'Flush_UF',
                     # Time = t_delay_Flush_UF, 
                     InletValve = pos['equiCap'])
                     # FlowRate = Felu_SEC)
    
    
    #%% Capture phases
    


    load_C = Phase(name='load_C',   
                 AirLoad = True)
    
    
    Buffer_Chase = Phase(name = 'Buffer_Chase',
                        B_Chase = True,
                        SampFlowRate = Fwash_C,
                        SampleValve = 0)
    
    Stop_Samp_Flow = Phase(name = 'Stop_Samp_Flow',
                           SampFlowRate = 0)
    
    
  
    
    Stop_frac = Phase(name = 'Stop_frac',
                      FractionateStop = True)
    

    
    wash1_C = Phase(name = 'wash1_C', 
                    Wash1_complete = True,
                    InletValve = pos['wash2Cap'],
                    FlowRate = Fwash_C, 
                    Pumpwash = True)
    

 
                       
    elu_C = Phase(name = 'elu_C',
                UV_Elu = True,
                InletValve = pos['eluCap'],
                FlowRate = Felu_C,
                Pumpwash = True)
    
    # elu_C = Phase(name = 'elu_C',
    #             Time = telu_C ,
    #             InletValve = pos['eluCap'],
    #             FlowRate = Felu_C,
    #             Outlet = 'out3',
    #             Pumpwash = True)
    
    
    
    cip1_C = Phase(name = 'cip1_C', #Phosphoric Acid 
                Time = tcip_C ,
                InletValve = pos['cip1Cap'],
                Step = 100,
                FlowRate = Fcip_C,
                Pumpwash = True)
    
    cip2_C = Phase(name = 'cip2_C', #6 M Guanidin HCl
                Time = tcip2_C ,
                InletValve = pos['cip2Cap'],
                Step = 100,
                FlowRate = Fload_C*2 ,
                Pumpwash = True)

    equi_C = Phase(name = 'equi_C',
            Time = tequi_C,
            InletValve = pos['equiCap'],
            FlowRate = Fequi_C)
    
    water_C = Phase(name = 'water_C',
                Time = treg_C,
                InletValve = pos['pumpA_h2o'],
                FlowRate = Freg_C,
                Pumpwash = True)

    
    storage_C = Phase(name = 'storage_C',
                Time = treg_C,
                InletValve = pos['pumpA_etoh'],
                FlowRate = Freg_C)
    


#%% Flush Pump phases
    
    water_Test = Phase(name = 'water_Test',
                       Time = 5 * 60.,
                       InletValve = pos['pumpB_h2o'],
                       FlowRate = 5.,
                       Step = 100.,
                       Outlet = 'out2')
                       # Pumpwash = True)
                       
    pumpA_waterFlush = Phase(name = 'pumpA_waterFlush',
                             InletValve = {'A':7}, 
                             Pumpwash = True)
    
    pumpA_EtOHFlush = Phase(name = 'pumpA_EtOHFlush',
                             InletValve = {'A':6}, 
                             Pumpwash = True)
                       
    pumpB_waterFlush = Phase(name = 'pumpB_waterFlush',
                             InletValve = {'B':5},
                             Step = 100, 
                             Pumpwash = True)
    
    
    pumpB_etohFlush = Phase(name = 'pumpB_etohFlush',
                             InletValve = {'B':6},
                             Step = 100, 
                             Pumpwash = True)
    
    SamplePump_WaterFlush = Phase(name = 'SamplePump_WaterFlush',
                             InletValve = {'S':3}, 
                             Pumpwash = True)

#%% Program
    
    """
            Inj Valve         VV1        VV2        Outlet
    Step 1: direct inject    ToCol    ColToOutlet   re-UF   #UF
    Step 2: manual load      ToLoop   LoopToOutlet  waste   #Capture Equi
    Step 3: direct inject    ToLoop   LoopToOutlet  out2    #Capture Load
    Step 4: manual load      ToLoop   LoopToOutlet  out2    #Capture Wash
    """
    
    
    
    phasesUF = [Step1, UF]
      
    phasesCaptureLoad = [Step3, load_C, Buffer_Chase, Stop_Samp_Flow]
    
    phasesCaptureWash = [Step4, wash1_C, AutozeroUV]
    
    phasesCaptureElu = [Step4, elu_C]

    phasesCIPCap = [Step2, cip1_C, cip2_C]
    
    phasesEquiCap =  [Step2, equi_C]
    
    phasesWaterCol = [Step2, water_C]
    
    phasesStorageCol = [Step2, storage_C]
    
    phasesClean = phasesCIPCap + phasesEquiCap + phasesWaterCol + phasesStorageCol

    ###
    startup = [Settings_phase] 
    
    ### 
    
    phases = startup + phasesUF + phasesCaptureLoad + phasesCaptureWash + phasesCaptureElu + phasesClean
    phases = startup + phasesUF
    
    
    #%% Process
    P = Process('UF_Opt_Model_1_0_TMPSP',phases,S)

    '''Control settings'''
  
    if runMode=='test':
        timeFactor = 30.
        noFlows = True
        useSimulatedRundata = True # always true in test mode
    else:  # 'real'
        timeFactor = 1.
        noFlows = False
        useSimulatedRundata = False

    #Event options
    
    
    AirLoad_par = {'Flowrate_Load': Fload_C,
                    'air_sensor': 'airSamp'}
    
     
    
    BufferChase_par = {'UVmin': 100,
                       'SlopeCriteria': 0.05,
                       'DelayTime': t_delay_UV_to_Out}
    
    Wash_C_par = {'Cond_min': 50.,
                'SlopeCriteria': 0.05 ,
                'DelayTime': t_delay_Cond_to_Out }
    
    UF_par2 = {'UF_factor': 10} 
    
    
    UF_par = {'StartupFlow': 3.0,
              # 'Kp': 0.2, 
              # 'Ki': 0,
              'ub': 2.0, 
              'lb': 0.2,
              'ub_Feed': 3.2}
    

    
    options = {'mode':runMode,
               'timeFactor':timeFactor,
               'sampleSignals':['uv1','uv2','cond','pH','flow','sysPres', 'airA', 'airB', 'airSamp' ,'concb', 'sampPres', 'preCPres', 'postCPres', 'weight1', 'weight2', 'tmpPres', 'feedPres', 'permPres', 'retPres', 'flowSamp'],
               'sampleTime':1.0,
               'monitor':'off',#write the seconds or 'off'
               'loops':[(None, P.e_sys_palarm, {}),
                        (None, P.e_samp_palarm, {}),
                        (None, P.e_airA_alarm, {}),
                        (None, P.e_airB_alarm, {}),
                        (None, P.e_airSamp_alarm, {}),
                        (None, P.e_getVolume_Samp, {}),
                        (None, P.e_Buffer_Chase_complete, BufferChase_par),
                        (None, P.e_Wash1_complete,  Wash_C_par),
                        (None, P.e_AirLoad, AirLoad_par),
                        # (None, P.e_ControlTMP, UF_par),
                        # (None, P.e_ControlTMP_discrete, UF_par),
                        (None, P.e_ControlTMP_discrete2, UF_par),
                        (None, P.e_UFStop, UF_par2)],
               'logData':True,
               'logRun':True,
               'allowExternalControl': True,  # {'closeFlag':False},
               'noFlows': noFlows, 
               'useSimulatedRundata': useSimulatedRundata}
    
    P.run(options)


if __name__ == '__main__':

    args = sys.argv[1:]
    if 'test' in args:
        runMode = 'test'
    elif 'real' in args:
        runMode = 'real'
    else:
        printc('No mode given. Running test mode',color='red')
        runMode='test'

    S = SystemPure(mode='test',connection = 'api', userName = 'Default', password = '')


    startClient(S, runMode=runMode)

