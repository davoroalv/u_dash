import dash
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.graph_objs as go
import pandas as pd
import datetime as dt
from datetime import timedelta
import numpy as np

app = dash.Dash()



df = pd.read_csv('u_data.csv')


df['pickup_local_time'] = pd.to_datetime(df['pickup_local_time'])
df['pickup_utc_time'] = pd.to_datetime(df['pickup_utc_time'])

df['dropoff_local_time'] = pd.to_datetime(df['dropoff_local_time'])
df['dropoff_utc_time'] = pd.to_datetime(df['dropoff_utc_time'])

df['request_local_time'] = pd.to_datetime(df['request_local_time'])
df['request_utc_time'] = pd.to_datetime(df['request_utc_time'])

# result is e.g. Week 25 of Year
df['request_local_week'] = df['request_local_time'].apply(lambda x: 'Week ' + str(x.strftime('%W') ))
# return day of the week - number
df['request_local_weekday_num'] = df['request_local_time'].apply(lambda x: (int(x.strftime('%w'))-1)%7 )
# return day of the week - Sunday, Monday etc.
df['request_local_weekday_str'] = df['request_local_time'].apply(lambda x: x.strftime('%A') )
df['request_local_weekday'] = (df['request_local_weekday_num']+1).astype(str) + ' - ' + df['request_local_weekday_str']
df['request_local_day'] = df['request_local_time'].apply(lambda x: x.date() )
df['request_local_hour_str'] = df['request_local_time'].apply(lambda x: str(x.hour)+':00' )
df['request_local_hour_num'] = df['request_local_time'].apply(lambda x: x.hour )

#find first ride so we can look at number of new users per week
df['first_ride'] = df.groupby(['rider_id'])['request_local_time'].rank(method='min')
df['first_ride_filter'] = df['first_ride'].apply(lambda x: 1 if x==1 else 0)

df['rider_cancel'] = df['trip_status'].apply(lambda x: 1 if x=='rider_canceled' else 0)
df['driver_cancel'] = df['trip_status'].apply(lambda x: 1 if x=='driver_canceled' else 0)
df['trip_canceled'] = df['trip_status'].apply(lambda x: 1 if 'canceled' in x else 0)
df['rider_cancel_fee_indicator'] = df.apply(lambda row: 1 if row['cancel_fee_usd']>0 and row['trip_status']=='rider_canceled' else 0,axis=1)
df['driver_cancel_fee_indicator'] = df.apply(lambda row: 1 if row['cancel_fee_usd']>0 and row['trip_status']=='driver_canceled' else 0,axis=1)

df['total_revenue_usd'] = df['cancel_fee_usd'] + df['trip_fare_usd']
# put trips into equal buckets for analysis around distance to pickup
df['quantile_dist_to_pickup'] = pd.qcut(df['distance_to_pickup'], q=10, precision=0)
df['quantile_esttime_to_pickup'] = pd.qcut(df['esttime_to_pickup']/60, q=10, precision=0)

df['dist_to_pickup_bucket'] = df['distance_to_pickup'].apply(lambda x:
                                                   '0. <.2 km' if x < .2 else
                                                   '1. <.3 km' if x < .3 else
                                                   '2. <.4 km' if x < .4 else
                                                   '3. <.5 km' if x < .5 else
                                                   '4. <.6 km' if x < .6 else
                                                   '5. <.7 km' if x < .7 else
                                                   '6. <.8 km' if x < .8 else
                                                   '7. <.9 km' if x < .9 else
                                                   '8. < 1 km' if x < 1 else
                                                   '9. 1+ km')

df['request_matched'] = df.apply(lambda row: 1 if row['request_type']=='Black' and row['vehicle_type']=='Black Car' else
                                             1 if row['request_type']=='UberX' and row['vehicle_type']=='UberX' else 0, axis = 1)

df = df.sort_values(by=['request_local_day'], ascending = True)

week_range = df[['request_local_week','request_local_day']].groupby(['request_local_week'])['request_local_day'].agg(['min','max']).reset_index()
week_range['week_range'] = week_range['min'].astype(str) + ' to ' + week_range['max'].astype(str)

df = df.merge(week_range, how = 'left', on='request_local_week')
df.drop(columns=['min', 'max'],inplace=True)



remove_drivers = ['e7db5836-9f58-5225-9e2d-c8993321a461']
df = df[~(df['driver_id'].isin(remove_drivers))]

######
###### DATA for Rider vs Driver Cancellation Rates
######
df_cancel_week = df.groupby(['week_range']).agg({'trip_id':'count',
                                                          'trip_fare_usd':'sum',
                                                          'rider_cancel':'sum',
                                                          'driver_cancel':'sum'}).reset_index()

df_cancel_week['perc_rider_canceled'] = df_cancel_week['rider_cancel']/df_cancel_week['trip_id']
df_cancel_week['perc_driver_canceled'] = df_cancel_week['driver_cancel']/df_cancel_week['trip_id']

######
###### END DATA for Rider vs Driver Cancellation Rates
######

######
###### DATA for Daily Revenue USD vs Rider Cancellation
######
df_cancel_day = df.groupby(['request_local_day']).agg({'trip_id':'count',
                                                          'trip_fare_usd':'sum',
                                                          'rider_cancel':'sum',
                                                          'driver_cancel':'sum',
                                                          'rider_cancel_fee_indicator':'sum',
                                                          'driver_cancel_fee_indicator':'sum'}).reset_index()
df_cancel_day['perc_rider_canceled'] = df_cancel_day['rider_cancel']/df_cancel_day['trip_id']
df_cancel_day['perc_driver_canceled'] = df_cancel_day['driver_cancel']/df_cancel_day['trip_id']
df_cancel_day['rider_cancel_fee_rate'] = df_cancel_day['rider_cancel_fee_indicator']/df_cancel_day['rider_cancel']
df_cancel_day['driver_cancel_fee_rate'] = df_cancel_day['driver_cancel_fee_indicator']/df_cancel_day['driver_cancel']
df_cancel_day['trip_fare_usd'] = round(df_cancel_day['trip_fare_usd'],0)
df_cancel_day['request_local_day'] = pd.to_datetime(df_cancel_day['request_local_day'])

min_day = df_cancel_day['request_local_day'].min()
max_day = df_cancel_day['request_local_day'].max()
start_day = max_day-dt.timedelta(days=14)
######
###### END DATA for Daily Revenue USD vs Rider Cancellation
######
df_distance = df.groupby(['dist_to_pickup_bucket','week_range']).agg({'trip_id':'count',
                                                             'rider_cancel':'sum',
                                                             'driver_cancel':'sum',
                                                             'rider_cancel_fee_indicator':'sum',
                                                             'driver_cancel_fee_indicator':'sum'}).reset_index()
df_distance['rider_cancel_rate'] = df_distance['rider_cancel']/df_distance['trip_id']
df_distance['driver_cancel_rate'] = df_distance['driver_cancel']/df_distance['trip_id']
df_distance['rider_cancel_fee_rate'] = df_distance['rider_cancel_fee_indicator']/df_distance['rider_cancel']
df_distance['driver_cancel_fee_rate'] = df_distance['driver_cancel_fee_indicator']/df_distance['driver_cancel']


######
###### DATA for Distance to Pickup By Week
######

week_options = []
for week in df['week_range'].unique():
    week_options.append({'label':str(week),'value':week})

######
###### END DATA for Distance to Pickup By Week
######

#for scaling purposes - meant as an example
city_options = [{'label':'Riyadh','value':1},
                {'label':'Jeddah','value':2},
                {'label':'Medina','value':3},
                {'label':'Mecca','value':4},
                {'label':'Dammam','value':5}]

app.layout = html.Div([
        html.Div([
        html.H4('Notes - City filter not currently working - Intended for future scaling. This value is used with a callback to update the DF. When writing the SQL query, would also need to pull in city_name from cities table'),
        html.Div([
        dcc.Dropdown(id='week1_picker',options=city_options, value=1)],
        style={'width': '40%', 'display': 'inline-block'}),

        html.Div([
            html.Button(
                id='submit3-button',
                n_clicks=0,
                children='Submit',
                style={'fontSize':24, 'marginLeft':'30px'}
            ),
        ], style={'display':'inline-block'})
        ]),
        #week level
        html.Div([
        html.H1('Cancel Rate by Week - Riders and Drivers')],
        style={'align-items': 'center'}),
        html.Div([
        html.H4('Notes - Looked at on a weekly basis to see if rider cancel rate is decreasing. In new weeks, we might have a few days of data (e.g. only Monday & Tuesday), but because the metrics here are rates - still comparable with previous weeks')],
        style={'align-items': 'center'}),
        html.Div([

            dcc.Graph(id='cancel_rider_vs_driver',
                    figure= {'data':[go.Scatter(
                            x=df_cancel_week['week_range'],
                            y=df_cancel_week['perc_rider_canceled'],
                            mode='lines+markers',
                            name='Rider Cancel Rate',
                            line=dict(color='firebrick')),

                            go.Scatter(
                            x=df_cancel_week['week_range'],
                            y=df_cancel_week['perc_driver_canceled'],
                            mode='lines+markers',
                            name='Driver Cancel Rate',
                            line=dict(color='royalblue') )],
                    'layout':go.Layout(
                        title='Rider vs Driver Cancel Rate',
                        xaxis={'title':'Weeks'},
                        yaxis={'title':'Cancel Rate (%)',
                                'tickformat':'.1%'}
                    )}
                    )

        ], style={'padding':50}),

        html.Div([
        html.H1('Daily Metric View - Adjustable with Filters'),
        html.H4('Notes - Daily view of metrics, and adjustable. Business partners would be able to adjust time range to get a better idea of the impact of certain changes, or a closer look at more specific time periods')
        ],
        style={'align-items': 'center'}),
        html.Div([
            html.H3('Select start and end dates:'),
            dcc.DatePickerRange(
                id='my_date_picker',
                min_date_allowed=min_day,
                max_date_allowed=max_day,
                start_date=start_day,
                end_date=max_day
            )
        ], style={'display':'inline-block'}),
        html.Div([
            html.Button(
                id='submit-button',
                n_clicks=0,
                children='Submit',
                style={'fontSize':24, 'marginLeft':'30px'}
            ),
        ], style={'display':'inline-block'}),
        html.Div([
            html.H4('Notes - Revenue USD vs Rider Cancel Rate: Changes implemented should reduce the rider cancel rate - as this happens, Revenue USD should increase'),
            dcc.Graph(id='rev_usd_vs_rider_cancel_rate',
                                figure= {'data':[go.Bar(
                                        x=df_cancel_day['request_local_day'],
                                        y=df_cancel_day['trip_fare_usd'],
                                        name='Trip Fare Revenue USD',
                                        marker=dict(color='firebrick')),

                                        go.Scatter(
                                        x=df_cancel_day['request_local_day'],
                                        y=df_cancel_day['perc_rider_canceled'],
                                        mode='lines+markers',
                                        name='Rider Cancel Rate',
                                        yaxis='y2',
                                        line=dict(color='royalblue') )],
                                'layout':go.Layout(
                                    title='Revenue USD vs Rider Cancel Rate',
                                    xaxis={'title':'Day'},
                                    yaxis=dict(title='Trip Fare Revenue USD'),
                                    yaxis2=dict(title='Rider Cancel Rate',
                                                tickformat='.1%',
                                                overlaying='y',
                                                side='right')
                                )}
                        )
        ], style={'padding':25})
        ,
        html.Div([
            html.H4('Notes - One theory is that Rider Cancel Rate is high because of a low Rider Cancel Fee Rate (i.e. Riders can cancel, and pay fees very little of the time). As Riders pay more fees (higher Rider Cancel Fee Rate) - the Rider Cancel Rate should decrease. '),
            dcc.Graph(id='cancel_vs_cancel_fee_rate',
                                figure= {'data':[go.Scatter(
                                        x=df_cancel_day['request_local_day'],
                                        y=df_cancel_day['perc_rider_canceled'],
                                        name='Rider Cancel Rate',
                                        line=dict(color='firebrick')),
                                        go.Scatter(
                                                x=df_cancel_day['request_local_day'],
                                                y=df_cancel_day['rider_cancel_fee_rate'],
                                                name='Rider Cancel Fee Rate',
                                                line=dict(color='firebrick', dash='dash')),

                                        go.Scatter(
                                        x=df_cancel_day['request_local_day'],
                                        y=df_cancel_day['perc_driver_canceled'],
                                        mode='lines+markers',
                                        name='Driver Cancel Rate',
                                        #yaxis='y2',
                                        line=dict(color='royalblue') ),
                                        go.Scatter(
                                        x=df_cancel_day['request_local_day'],
                                        y=df_cancel_day['driver_cancel_fee_rate'],
                                        mode='lines+markers',
                                        name='Driver Cancel Fee Rate',
                                        #yaxis='y2',
                                        line=dict(color='royalblue',dash='dash') )],
                                'layout':go.Layout(
                                    title='Rider vs Driver, Cancel vs Cancel Fee Rate',
                                    xaxis={'title':'Day'},
                                    yaxis=dict(title='Cancel (Fee) Rate',tickformat='.1%')
                                    # yaxis2=dict(title='Rider Cancel Rate',
                                    #             tickformat='.1%',
                                    #             overlaying='y',
                                    #             side='right')
                                )}
                        )
        ], style={'padding':25})
        ,
        # Week VS Week
        html.Div([
        html.H4('Notes - Compare Week-on-Week. Here we can track the changes at a weekly level to see what the outcome is - e.g. are higher cancel fees causing a lower rider cancel rate.'),
        html.Div([
        dcc.Dropdown(id='week1_picker',options=week_options,value=list(df_cancel_week['week_range'].unique())[0])],
        style={'width': '40%', 'display': 'inline-block'}),
        html.Div([
        dcc.Dropdown(id='week2_picker',options=week_options,value=list(df_cancel_week['week_range'].unique())[1])],
        style={'width': '40%', 'display': 'inline-block'}),
        html.Div([
            html.Button(
                id='submit2-button',
                n_clicks=0,
                children='Submit',
                style={'fontSize':24, 'marginLeft':'30px'}
            ),
        ], style={'display':'inline-block'}),
            dcc.Graph(id='week_vs_week',
                                figure= {'data':[go.Scatter(
                                        x=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[0]]['dist_to_pickup_bucket'],
                                        y=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[0]]['rider_cancel_rate'],
                                        name='Week1- Rider Cancel Rate',
                                        line=dict(color='firebrick')),
                                        go.Scatter(
                                        x=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[0]]['dist_to_pickup_bucket'],
                                        y=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[0]]['rider_cancel_fee_rate'],
                                        name='Week1- Rider Cancel Fee  Rate',
                                        #yaxis='y2',
                                        line=dict(color='firebrick', dash='dash')),

                                        go.Scatter(
                                        x=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[1]]['dist_to_pickup_bucket'],
                                        y=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[1]]['rider_cancel_rate'],
                                        name='Week2- Rider Cancel Rate',
                                        line=dict(color='royalblue')),
                                        go.Scatter(
                                        x=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[1]]['dist_to_pickup_bucket'],
                                        y=df_distance[df_distance['week_range']==list(df_distance['week_range'].unique())[1]]['rider_cancel_fee_rate'],
                                        mode='lines+markers',
                                        name='Week2- Rider Cancel Fee Rate',
                                        #yaxis='y2',
                                        line=dict(color='royalblue',dash='dash') )],
                                'layout':go.Layout(
                                    title='% of Trips vs Rider Cancel Rate by Distance',
                                    xaxis={'title':'Distance Bucket'},
                                    yaxis=dict(title='Cancel (Fee) Rate',tickformat='.1%')
                                )}
                        )
        ], style={'padding':25})


        ],style={'width': '95%', 'padding':25, 'display': 'inline-block'} )


@app.callback(
    Output('rev_usd_vs_rider_cancel_rate', 'figure'),
    [Input('submit-button', 'n_clicks')],
    [State('my_date_picker', 'start_date'),
    State('my_date_picker', 'end_date')])
def update_graph(n_clicks, start_date, end_date):
    # start = datetime.strptime(start_date[:10], '%Y-%m-%d')
    # end = datetime.strptime(end_date[:10], '%Y-%m-%d')
    start = start_date
    end = end_date
    df_temp = df_cancel_day[(df_cancel_day['request_local_day']>=start) &(df_cancel_day['request_local_day']<=end)]
    # traces = []
    # traces.append({'x':df_temp['request_local_day'], 'y': df.close, 'name':tic})
    fig = {'data':[go.Bar(
            x=df_temp['request_local_day'],
            y=df_temp['trip_fare_usd'],
            name='Trip Fare Revenue USD',
            marker=dict(color='firebrick')),

            go.Scatter(
            x=df_temp['request_local_day'],
            y=df_temp['perc_rider_canceled'],
            mode='lines+markers',
            name='Rider Cancel Rate',
            yaxis='y2',
            line=dict(color='royalblue') )],
    'layout':go.Layout(
        title='Revenue USD vs Rider Cancel Rate',
        xaxis={'title':'Day'},
        yaxis=dict(title='Revenue USD'),
        yaxis2=dict(title='Rider Cancel Rate',
                    tickformat='.1%',
                    overlaying='y',
                    side='right')
    )}
    return fig

@app.callback(
    Output('cancel_vs_cancel_fee_rate', 'figure'),
    [Input('submit-button', 'n_clicks')],
    [State('my_date_picker', 'start_date'),
    State('my_date_picker', 'end_date')])
def update_fee_graph(n_clicks, start_date, end_date):
    start = start_date
    end = end_date
    df_temp = df_cancel_day[(df_cancel_day['request_local_day']>=start) &(df_cancel_day['request_local_day']<=end)]
    # traces = []
    # traces.append({'x':df_temp['request_local_day'], 'y': df.close, 'name':tic})
    fig = {'data':[go.Scatter(
            x=df_temp['request_local_day'],
            y=df_temp['perc_rider_canceled'],
            name='Rider Cancel Rate',
            line=dict(color='firebrick')),
            go.Scatter(
                    x=df_temp['request_local_day'],
                    y=df_temp['rider_cancel_fee_rate'],
                    name='Rider Cancel Fee Rate',
                    line=dict(color='firebrick', dash='dash')),

            go.Scatter(
            x=df_temp['request_local_day'],
            y=df_temp['perc_driver_canceled'],
            mode='lines+markers',
            name='Driver Cancel Rate',
            #yaxis='y2',
            line=dict(color='royalblue') ),
            go.Scatter(
            x=df_temp['request_local_day'],
            y=df_temp['driver_cancel_fee_rate'],
            mode='lines+markers',
            name='Driver Cancel Fee Rate',
            #yaxis='y2',
            line=dict(color='royalblue',dash='dash') )],
    'layout':go.Layout(
        title='Rider vs Driver, Cancel vs Cancel Fee Rate',
        xaxis={'title':'Day'},
        yaxis=dict(title='Cancel (Fee) Rate',tickformat='.1%')
        # yaxis2=dict(title='Rider Cancel Rate',
        #             tickformat='.1%',
        #             overlaying='y',
        #             side='right')
    )}
    return fig

@app.callback(
    Output('week_vs_week', 'figure'),
    [Input('submit2-button', 'n_clicks')],
    [State('week1_picker', 'value'),
    State('week2_picker', 'value')])
def update_week_graph(n_clicks, value_one, value_two):
    week1 = value_one
    week2 = value_two
    df_one = df_distance[df_distance['week_range']==value_one]
    df_two = df_distance[df_distance['week_range']==value_two]
    # traces = []
    # traces.append({'x':df_temp['request_local_day'], 'y': df.close, 'name':tic})
    fig = {'data':[go.Scatter(
            x=df_one['dist_to_pickup_bucket'],
            y=df_one['rider_cancel_rate'],
            name='Week1- Rider Cancel Rate',
            line=dict(color='firebrick')),
            go.Scatter(
                    x=df_one['dist_to_pickup_bucket'],
                    y=df_one['rider_cancel_fee_rate'],
                    name='Week1- Rider Cancel Fee Rate',
                    #yaxis='y2',
                    line=dict(color='firebrick', dash='dash')),

            go.Scatter(
            x=df_two['dist_to_pickup_bucket'],
            y=df_two['rider_cancel_rate'],
            name='Week2- Rider Cancel Rate',
            line=dict(color='royalblue')),
            go.Scatter(
            x=df_two['dist_to_pickup_bucket'],
            y=df_two['rider_cancel_fee_rate'],
            mode='lines+markers',
            name='Week2- Rider Cancel Fee Rate',
            #yaxis='y2',
            line=dict(color='royalblue',dash='dash') )],
    'layout':go.Layout(
        title='% of Trips vs Rider Cancel Rate by Distance',
        xaxis={'title':'Distance Bucket'},
        yaxis=dict(title='Rider Cancel (Fee) Rate',tickformat='.1%')
        # yaxis2=dict(title='Rider Cancel Rate',
        #             tickformat='.1%',
        #             overlaying='y',
        #             side='right')
    )}
    return fig



if __name__ == '__main__':
    app.run()
