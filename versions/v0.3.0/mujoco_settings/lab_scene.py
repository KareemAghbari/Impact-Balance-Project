import xml.etree.ElementTree as ET


def dress_lab(scene):
    world = scene.find("worldbody")
    visual = ET.SubElement(scene.getroot(),"visual")
    ET.SubElement(visual,"headlight",ambient=".42 .43 .45",diffuse=".65 .65 .65")
    ET.SubElement(world,"light",pos="1 1 2",dir="-.4 -.5 -1",directional="true",
                  diffuse=".65 .62 .56",castshadow="false")
    ET.SubElement(world,"light",pos="-1 -.5 1",dir=".7 .4 -1",directional="true",
                  diffuse=".45 .55 .65",castshadow="false")
    asset = ET.SubElement(scene.getroot(), "asset")
    ET.SubElement(asset,"texture",name="lab_tiles",type="2d",builtin="checker",
                  rgb1=".24 .30 .32",rgb2=".27 .33 .35",width="256",height="256")
    ET.SubElement(asset,"material",name="resin",texture="lab_tiles",texrepeat="16 16",
                  reflectance=".10",texuniform="true")
    world.find("geom[@name='floor']").set("material","resin")
    dark=".075 .105 .12 1"
    orange=".95 .31 .07 1"
    teal=".08 .73 .76 1"
    steel=".48 .55 .56 1"
    def part(parent,kind,pos,size,color,**extras):
        # Panels and lab furniture are visible but have no mass or contact surfaces.
        attrs=dict(type=kind,pos=" ".join(map(str,pos)),size=" ".join(map(str,size)),
                   rgba=color,mass="0",contype="0",conaffinity="0")
        ET.SubElement(parent,"geom",**attrs,**extras)
    robot=world.find("body[@name='chassis_box']")
    robot.find("geom[@name='chassis_box']").set("rgba",dark)
    for side in (-1,1):
        part(robot,"box",(0,side*.035,.09),(.018,.002,.067),orange)
        for z in (.04,.054,.068):
            part(robot,"box",(-.001,side*.038,z),(.013,.001,.002),dark)
        for z in (.029,.15):
            part(robot,"sphere",(.012,side*.038,z),(.002,),steel)

        part(robot,"cylinder",(.022,side*.015,.133),(.010,.003),steel,euler="0 90 0")
        part(robot,"cylinder",(.026,side*.015,.133),(.007,.002),teal,euler="0 90 0")
    part(robot,"box",(.021,0,.132),(.002,.034,.021),dark)
    part(robot,"box",(-.021,0,.092),(.002,.026,.047),steel)
    for z in (.064,.073,.082,.091,.100):
        part(robot,"box",(-.024,0,z),(.001,.019,.002),dark)
    part(robot,"box",(-.024,.012,.121),(.001,.006,.002),teal)
    part(robot,"box",(0,0,.168),(.012,.022,.0018),teal)
    for name,side in (("wheel",1),("second_wheel",-1)):
        wheel=robot.find(f"body[@name='{name}']")
        for radius,color,y in ((.025,steel,.013),(.019,dark,.0145),(.007,orange,.016)):
            part(wheel,"cylinder",(0,side*y,0),(radius,.001),color,euler="90 0 0")
        for x in (-.012,.012):
            part(wheel,"sphere",(x,side*.016,0),(.002,),steel)

    for side in (-1,1):
        part(world,"box",(0,side*.27,.0003),(2,.004,.0003),orange)
    for i in range(-12,13):
        part(world,"box",(i*.10,.25,.0004),(.001,.012,.0003),steel)
    for side in (-1,1):
        y=side*.94
        part(world,"box",(0,side*1.22,.5),(2.6,.018,.50),".28 .36 .40 1")
        for x in (-1.1,0,1.1):
            part(world,"box",(x,y,.33),(.43,.16,.016),steel)
            for dx in (-.38,.38):
                part(world,"box",(x+dx,y,.16),(.016,.11,.16),dark)
            part(world,"box",(x,y,.49),(.16,.016,.10),dark)
            part(world,"box",(x,y-side*.018,.49),(.145,.002,.083),".035 .16 .20 1")
            for n in range(7):
                part(world,"box",(x-.116+n*.038,y-side*.021,.46+n%3*.014),(.012,.001,.012+n%3*.005),teal)
            part(world,"box",(x+.29,y,.39),(.075,.07,.043),orange)
        part(world,"box",(0,side*1.19,.79),(2.5,.008,.009),".8 .95 1 1")
